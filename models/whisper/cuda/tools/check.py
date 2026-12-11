"""Correctness checks of the Multimodal.cpp Whisper engine against reference golden dumps.

  components: mel and encoder output vs golden .npy (clip 0)
  transcripts: token-for-token agreement with golden.jsonl, run serially (c1) and concurrently (cN)
Run: python -I check.py --lib libvcw.so --model pack --golden gdir --fixtures x.jsonl [--concurrency 16]
"""
import argparse
import json
import sys
import time
import wave
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "server"))
from vcw_server import Engine  # noqa: E402


def pcm_bytes(path):
    with wave.open(str(path), "rb") as w:
        return w.readframes(w.getnframes())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lib", required=True); ap.add_argument("--model", required=True)
    ap.add_argument("--golden", required=True); ap.add_argument("--fixtures", required=True)
    ap.add_argument("--limit", type=int, default=0); ap.add_argument("--concurrency", type=int, default=16)
    ap.add_argument("--max-slots", type=int, default=32); ap.add_argument("--max-enc-batch", type=int, default=4)
    ap.add_argument("--no-graphs", action="store_true"); ap.add_argument("--out")
    a = ap.parse_args()
    eng = Engine(a.lib, a.model, a.max_slots, a.max_enc_batch, not a.no_graphs)
    gdir = Path(a.golden)
    gold = {r["id"]: r for r in (json.loads(l) for l in open(gdir / "golden.jsonl"))}
    rows = [json.loads(l) for l in open(a.fixtures)]
    base = Path(a.fixtures).parent
    rows = [r for r in rows if r["id"] in gold][: a.limit or None]
    pcms = {}
    for r in rows:
        p = Path(r.get("audio_path") or r.get("resolved_audio_path"))
        pcms[r["id"]] = pcm_bytes(p if p.is_absolute() else base / p)
    report = {}
    if (gdir / "mel_f16.npy").exists():
        import ctypes
        first = rows[0]["id"] if rows else None
        ref_first = json.loads(open(gdir / "golden.jsonl").readline())["id"]
        if first == ref_first:
            pcm = pcms[first]; n = len(pcm) // 2
            buf = (ctypes.c_int16 * n).from_buffer_copy(pcm)
            mel = np.zeros((3000, 128), dtype=np.float16)
            assert eng.lib.vcw_debug_mel(eng.handle, buf, n, mel.ctypes.data) == 0
            ref = np.load(gdir / "mel_f16.npy").T  # [3000,128]
            d = np.abs(mel.astype(np.float32) - ref.astype(np.float32))
            report["mel"] = {"max_abs": float(d.max()), "frac_equal": float((mel == ref).mean())}
            enc = np.zeros((1500, 1280), dtype=np.float16)
            assert eng.lib.vcw_debug_encoder(eng.handle, buf, n, enc.ctypes.data) == 0
            eref = np.load(gdir / "enc_out_f16.npy")
            np.save(gdir / "enc_out_multimodal.npy", enc.astype(np.float32))
            d = np.abs(enc.astype(np.float32) - eref)
            report["encoder"] = {"max_abs": float(d.max()), "mean_abs": float(d.mean()),
                                 "frac_equal": float((enc.astype(np.float32) == eref).mean()),
                                 "rel_l2": float(np.linalg.norm(enc.astype(np.float32) - eref) / np.linalg.norm(eref))}

    def run(ids, conc):
        out = {}
        t0 = time.perf_counter()
        with ThreadPoolExecutor(conc) as ex:
            for i, res in zip(ids, ex.map(lambda i: eng.transcribe_pcm(pcms[i]), ids)):
                text, toks, st = res
                out[i] = {"text": text, "tokens": toks, "steps": st.steps, "enc_ms": st.encode_ms, "dec_ms": st.decode_ms}
        return out, time.perf_counter() - t0

    ids = [r["id"] for r in rows]
    for conc in (1, a.concurrency):
        out, dt = run(ids, conc)
        same = sum(out[i]["tokens"] == gold[i]["tokens"] for i in ids)
        text_same = sum(out[i]["text"] == gold[i]["text"] for i in ids)
        report[f"c{conc}"] = {"clips": len(ids), "token_identical": same, "text_identical": text_same,
                              "seconds": dt, "rps": len(ids) / dt,
                              "diffs": [{"id": i, "ref": gold[i]["text"], "got": out[i]["text"]}
                                        for i in ids if out[i]["tokens"] != gold[i]["tokens"]][:8]}
        if conc == 1:
            serial = out
    report["c1_vs_cN_identical"] = sum(serial[i]["tokens"] == out[i]["tokens"] for i in ids)
    print(json.dumps(report, indent=1))
    if a.out:
        Path(a.out).write_text(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
