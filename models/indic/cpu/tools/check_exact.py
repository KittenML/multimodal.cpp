#!/usr/bin/env python3
"""Exactness ladder for the Multimodal.cpp Indic CPU engine vs the vendor pipeline (CPU host only).

Rungs (each reported separately; nothing is inferred from a lower rung):
  E1 encoder bits: vendor features -> stock encoder (Python ORT wheel) vs
     (a) same graph through the C++ engine (ORT C release), (b) P-table graph (Python ORT),
     (c) P-table graph through the C++ engine; at several intra-op thread counts.
  E2 frontend: native C++ filterbank vs the vendor TorchScript preprocessor (max |diff|).
  E3 transcripts: vendor model_onnx.py forward (CTC and RNNT) vs the C++ engine on PCM input,
     and vs the C++ engine on vendor features (isolates the frontend).

  envs/indic/bin/python check_exact.py --assets assets/indic --lib build/libmm_indic.so \
      --fixtures fixtures/fleurs-hi-128/fixtures.jsonl --limit 128 --out work/lab/exact.json
"""
import argparse
import ctypes
import hashlib
import importlib.util
import json
import os
import sys
import time
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = ""
import numpy as np  # noqa: E402
import onnxruntime as ort  # noqa: E402
import soundfile as sf  # noqa: E402
import torch  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "python"))
from mm_indic_server import Config  # noqa: E402


def sha(b):
    return hashlib.sha256(b).hexdigest()


class CEngine:
    def __init__(self, lib, assets, decoding, threads, encoder=None, frontend=0, cache=1, ctc_fast=0, joint_block=1,
                 cores=None, decoder_threads=0, global_pool=0):
        self.lib = ctypes.CDLL(str(lib))
        L = self.lib
        L.mm_indic_create.restype = ctypes.c_void_p
        L.mm_indic_create.argtypes = [ctypes.POINTER(Config)]
        L.mm_indic_last_error.restype = ctypes.c_char_p
        L.mm_indic_last_error.argtypes = [ctypes.c_void_p]
        for fn in ("mm_indic_transcribe_pcm16",):
            getattr(L, fn).argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_char_p,
                                       ctypes.c_size_t, ctypes.POINTER(ctypes.c_double)]
        L.mm_indic_transcribe_features.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int64, ctypes.c_int64,
                                                   ctypes.c_char_p, ctypes.c_size_t, ctypes.POINTER(ctypes.c_double)]
        L.mm_indic_features.restype = ctypes.c_int64
        L.mm_indic_features.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_void_p,
                                        ctypes.c_int64, ctypes.POINTER(ctypes.c_int64)]
        L.mm_indic_encode_features.restype = ctypes.c_int64
        L.mm_indic_encode_features.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int64, ctypes.c_int64,
                                               ctypes.c_void_p, ctypes.c_size_t]
        self.cfg = Config(str(assets).encode(), str(encoder).encode() if encoder else None, b"hi",
                          1 if decoding == "rnnt" else 0, threads, 1, 1, cache, frontend, decoder_threads,
                          cores.encode() if cores else None, ctc_fast, joint_block, 1e-3, global_pool, None, 1)
        self.h = L.mm_indic_create(ctypes.byref(self.cfg))
        if not self.h:
            raise RuntimeError("mm_indic_create: " + L.mm_indic_last_error(None).decode())

    def text_pcm(self, pcm16):
        buf = ctypes.create_string_buffer(1 << 16)
        st = (ctypes.c_double * 16)()
        r = self.lib.mm_indic_transcribe_pcm16(self.h, pcm16.ctypes.data, pcm16.size, buf, len(buf), st)
        if r < 0:
            raise RuntimeError(self.lib.mm_indic_last_error(self.h).decode())
        return buf.value.decode(), list(st)

    def text_feats(self, feats, valid):
        f = np.ascontiguousarray(feats, dtype=np.float32)
        buf = ctypes.create_string_buffer(1 << 16)
        st = (ctypes.c_double * 16)()
        r = self.lib.mm_indic_transcribe_features(self.h, f.ctypes.data, f.shape[-1], int(valid), buf, len(buf), st)
        if r < 0:
            raise RuntimeError(self.lib.mm_indic_last_error(self.h).decode())
        return buf.value.decode(), list(st)

    def feats(self, pcm16):
        nv = ctypes.c_int64()
        F = self.lib.mm_indic_features(self.h, pcm16.ctypes.data, pcm16.size, None, 0, ctypes.byref(nv))
        out = np.zeros((80, F), np.float32)
        self.lib.mm_indic_features(self.h, pcm16.ctypes.data, pcm16.size, out.ctypes.data, F, ctypes.byref(nv))
        return out, nv.value

    def encode(self, feats, valid):
        f = np.ascontiguousarray(feats, dtype=np.float32)
        cap = 1024 * (f.shape[-1] // 4 + 8)
        out = np.zeros(cap, np.float32)
        T = self.lib.mm_indic_encode_features(self.h, f.ctypes.data, f.shape[-1], int(valid), out.ctypes.data, cap)
        if T < 0:
            raise RuntimeError(self.lib.mm_indic_last_error(self.h).decode())
        return out[:1024 * T].reshape(1, 1024, T)


def load_vendor(assets):
    spec = importlib.util.spec_from_file_location("pinned_indic_onnx", str(assets / "model_onnx.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    cfg = mod.IndicASRConfig(ts_folder=str(assets), BLANK_ID=256, RNNT_MAX_SYMBOLS=10, PRED_RNN_LAYERS=2,
                             PRED_RNN_HIDDEN_DIM=640, SOS=256)
    model = mod.IndicASRModel(cfg)
    model.eval()
    model.models["preprocessor"].eval()
    return model


def sess(path, threads):
    so = ort.SessionOptions()
    so.intra_op_num_threads = threads
    so.inter_op_num_threads = 1
    so.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    return ort.InferenceSession(str(path), so, providers=["CPUExecutionProvider"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--assets", type=Path, required=True)
    ap.add_argument("--lib", type=Path, required=True)
    ap.add_argument("--fixtures", type=Path, required=True)
    ap.add_argument("--limit", type=int, default=16)
    ap.add_argument("--ptable", type=Path)
    ap.add_argument("--threads", default="1,5")
    ap.add_argument("--rungs", default="E1,E2,E3")
    ap.add_argument("--e3-variants", default=None,
                    help='JSON {"ctc": {"name": {CEngine kwargs}}, "rnnt": {...}}; default base+fast')
    ap.add_argument("--e3-native-only", action="store_true", help="skip the vendor-features path in E3")
    ap.add_argument("--pool", type=int, default=0, help="global_pool for the E2 engine (one ORT env per process)")
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    torch.set_num_threads(1)
    rows = [json.loads(l) for l in a.fixtures.read_text().splitlines() if l.strip()][: a.limit]
    base = a.fixtures.parent
    threads = [int(t) for t in a.threads.split(",")]
    rungs = set(a.rungs.split(","))
    vendor = load_vendor(a.assets)
    pre = vendor.models["preprocessor"]
    report = {"clips": len(rows), "threads": threads, "ort": ort.__version__, "torch": torch.__version__}

    def vfeat(pcm16):
        wav = torch.from_numpy(pcm16.astype(np.float32) / 32768).unsqueeze(0)
        with torch.inference_mode():
            f, ln = pre(input_signal=wav, length=torch.tensor([wav.shape[-1]]))
        return f.numpy(), ln.numpy()

    clips = []
    for r in rows:
        pcm, sr = sf.read(str(base / r["audio_path"]), dtype="int16")
        assert sr == 16000 and pcm.ndim == 1
        clips.append((r["id"], np.ascontiguousarray(pcm)))

    if "E1" in rungs:
        e1 = {}
        stock = {t: sess(a.assets / "assets/encoder.onnx", t) for t in threads}
        pt = {t: sess(a.ptable, t) for t in threads} if a.ptable else {}
        ceng = {t: CEngine(a.lib, a.assets, "ctc", t) for t in threads}
        cpt = {t: CEngine(a.lib, a.assets, "ctc", t, encoder=a.ptable) for t in threads} if a.ptable else {}
        ref_t = threads[0]
        for cid, pcm in clips:
            f, ln = vfeat(pcm)
            feed = {"audio_signal": f, "length": ln.astype(np.int64)}
            ref = stock[ref_t].run(["outputs"], feed)[0]
            row = {"T": int(ref.shape[-1]), "ref_sha": sha(ref.tobytes())}
            for t in threads:
                row[f"stock_py_t{t}"] = bool(np.array_equal(stock[t].run(["outputs"], feed)[0].view(np.uint32), ref.view(np.uint32)))
                row[f"stock_c_t{t}"] = bool(np.array_equal(ceng[t].encode(f[0], ln[0]).view(np.uint32), ref.view(np.uint32)))
                if a.ptable:
                    o = pt[t].run(["outputs"], feed)[0]
                    row[f"ptable_py_t{t}"] = bool(np.array_equal(o.view(np.uint32), ref.view(np.uint32)))
                    row[f"ptable_py_t{t}_maxabs"] = float(np.max(np.abs(o - ref)))
                    oc = cpt[t].encode(f[0], ln[0])
                    row[f"ptable_c_t{t}"] = bool(np.array_equal(oc.view(np.uint32), ref.view(np.uint32)))
            e1[cid] = row
        keys = [k for k in next(iter(e1.values())) if k not in ("T", "ref_sha") and not k.endswith("maxabs")]
        report["E1"] = {"bit_identical_counts": {k: sum(v[k] for v in e1.values()) for k in keys},
                        "max_abs_ptable": max((v.get(f"ptable_py_t{threads[0]}_maxabs", 0.0) for v in e1.values()), default=None),
                        "per_clip": e1}
        del stock, pt, ceng, cpt
        print(json.dumps({"E1": report["E1"]["bit_identical_counts"], "n": len(e1)}), flush=True)

    if "E2" in rungs:
        c = CEngine(a.lib, a.assets, "ctc", 1, global_pool=a.pool)
        worst = 0.0
        e2 = {}
        for cid, pcm in clips:
            f, ln = vfeat(pcm)
            nf, nv = c.feats(pcm)
            same_shape = f.shape[1:] == nf.shape and int(ln[0]) == nv
            d = float(np.max(np.abs(f[0] - nf))) if same_shape else None
            e2[cid] = {"shape_ok": bool(same_shape), "vendor_shape": list(f.shape), "native_shape": list(nf.shape),
                       "valid": [int(ln[0]), int(nv)], "max_abs": d,
                       "bit_identical": bool(same_shape and np.array_equal(f[0].view(np.uint32), nf.view(np.uint32)))}
            if d is not None:
                worst = max(worst, d)
        report["E2"] = {"shape_ok": sum(v["shape_ok"] for v in e2.values()), "max_abs": worst,
                        "bit_identical": sum(v["bit_identical"] for v in e2.values()), "per_clip": e2}
        print(json.dumps({"E2": {k: v for k, v in report["E2"].items() if k != "per_clip"}}), flush=True)

    if "E3" in rungs:
        e3 = {}
        variants = json.loads(a.e3_variants) if a.e3_variants else {
            "ctc": {"base": dict(), "fast": dict(ctc_fast=1)}, "rnnt": {"base": dict(), "fast": dict(joint_block=16)}}
        for dec in [d for d in ("ctc", "rnnt") if d in variants]:
            engines = {k: CEngine(a.lib, a.assets, dec, 5, encoder=a.ptable, **kw) for k, kw in variants[dec].items()}
            for cid, pcm in clips:
                wav = torch.from_numpy(pcm.astype(np.float32) / 32768).unsqueeze(0)
                t0 = time.perf_counter()
                with torch.inference_mode():
                    vt = vendor(wav, "hi", dec)
                vms = (time.perf_counter() - t0) * 1e3
                f, ln = vfeat(pcm)
                row = {"vendor": vt, "vendor_ms": vms}
                for k, eng in engines.items():
                    ct, st = eng.text_pcm(pcm)
                    cf = ct if a.e3_native_only else eng.text_feats(f[0], ln[0])[0]
                    row[k] = {"native_pcm_same": ct == vt, "vendor_feats_same": cf == vt,
                              "native_text": ct if ct != vt else None, "feats_text": cf if cf != vt else None,
                              "ms": st[3], "dec_runs": st[5], "steps": st[6], "tokens": st[7], "fallbacks": st[11],
                              "joint_runs": st[12]}
                e3.setdefault(cid, {})[dec] = row
        report["E3"] = {f"{dec}.{k}": {"native_pcm_identical": sum(v[dec][k]["native_pcm_same"] for v in e3.values()),
                                       "vendor_feats_identical": sum(v[dec][k]["vendor_feats_same"] for v in e3.values()),
                                       "fallbacks": sum(v[dec][k]["fallbacks"] for v in e3.values()),
                                       "n": len(e3)} for dec in variants for k in variants[dec]}
        report["E3"]["per_clip"] = e3
        print(json.dumps({"E3": {k: v for k, v in report["E3"].items() if k != "per_clip"}}), flush=True)
    a.out.write_text(json.dumps(report, indent=1, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
