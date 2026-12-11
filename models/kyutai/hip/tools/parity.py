"""Parity of the native Kyutai HIP engine against the pinned moshi reference (offline test, never serving).

Checks (each prints one JSON line; everything also goes to --out):
  entries   C++ script_to_entries == moshi prepare_script on N fixtures (tokens, text, padding), exact
  fsm       C++ StateMachine.process == moshi on random token streams, exact (outputs + end_step)
  backbone  teacher-forced: the reference generate() is run on B fixtures; every forward_text input is recorded and
            fed to kyh_test_backbone; compares the out_norm output and text logits (max/mean abs, argmax agreement)
            and checks batch invariance (row 0 at B rows == row 0 alone, bytes)
  mimi      the reference's frames are decoded by moshi Mimi (streaming, fp32) and by kyh_test_mimi; PCM error and
            batch invariance

Usage (on the XTX host, reference env):
  python parity.py --lib work/kh/kb/libkyutai_hip.so --pack work/kh/pack --assets work/kh/assets/kyutai \
      --fixtures work/kh/board/fixtures/load-en.jsonl --out work/kh/runs/parity.json
"""
from __future__ import annotations

import argparse
import ctypes as C
import json
import random
import sys
import time
from pathlib import Path

import numpy as np


def load_lib(path):
    lib = C.CDLL(path)
    lib.kyh_create.restype = C.c_void_p
    lib.kyh_create.argtypes = [C.c_char_p, C.c_char_p, C.c_void_p, C.c_char_p, C.c_size_t]
    lib.kyh_destroy.argtypes = [C.c_void_p]
    lib.kyh_test_backbone.argtypes = [C.c_void_p, C.c_int, C.c_int, C.c_void_p, C.c_void_p, C.c_void_p]
    lib.kyh_test_mimi.argtypes = [C.c_void_p, C.c_int, C.c_int, C.c_void_p, C.c_void_p]
    lib.kyh_test_entries.restype = C.c_size_t
    lib.kyh_test_entries.argtypes = [C.c_void_p, C.c_char_p, C.c_char_p, C.c_size_t]
    lib.kyh_test_fsm.argtypes = [C.c_void_p, C.c_char_p, C.c_int, C.c_void_p, C.c_void_p]
    lib.kyh_last_error.restype = C.c_char_p
    lib.kyh_last_error.argtypes = [C.c_void_p]
    return lib


class Opt(C.Structure):
    _fields_ = [("max_rows", C.c_int), ("use_graphs", C.c_int), ("max_steps", C.c_int), ("device", C.c_int),
                ("mimi_overlap", C.c_int), ("verbose", C.c_int)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lib", required=True)
    ap.add_argument("--pack", required=True)
    ap.add_argument("--assets", required=True)
    ap.add_argument("--fixtures", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--n-entries", type=int, default=400)
    ap.add_argument("--rows", type=int, default=4)
    ap.add_argument("--checks", default="entries,fsm,backbone,mimi")
    a = ap.parse_args()
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import torch
    from export_pack import load_tts, SETTINGS
    torch.set_grad_enabled(False)
    tts, cfg, _ = load_tts(Path(a.assets), "cuda")
    lib = load_lib(a.lib)
    opt = Opt(max_rows=max(4, a.rows), use_graphs=0, max_steps=3000, device=0, mimi_overlap=0, verbose=0)
    err = C.create_string_buffer(1024)
    eng = lib.kyh_create(a.pack.encode(), b"", C.byref(opt), err, 1024)
    if not eng:
        raise SystemExit("kyh_create failed: " + err.value.decode())
    fixtures = [json.loads(l) for l in Path(a.fixtures).read_text().splitlines() if l.strip()]
    results = {}
    checks = a.checks.split(",")

    def emit(name, r):
        results[name] = r
        print(json.dumps({name: r}), flush=True)

    if "entries" in checks:
        bad = []
        buf = C.create_string_buffer(1 << 20)
        for fx in fixtures[: a.n_entries]:
            ref = tts.prepare_script([fx["text"]], padding_between=SETTINGS["padding_between"])
            ref_j = [{"tokens": list(e.tokens), "text": e.text, "padding": e.padding} for e in ref]
            lib.kyh_test_entries(eng, fx["text"].encode(), buf, 1 << 20)
            ours = json.loads(buf.value.decode())
            if ours != ref_j:
                bad.append(fx["id"])
        emit("entries", {"n": min(a.n_entries, len(fixtures)), "mismatch": len(bad), "examples": bad[:5]})

    if "fsm" in checks:
        rng = random.Random(1)
        bad = 0
        n = 0
        for fx in fixtures[:100]:
            T = 200
            sampled = [rng.choice([0, 3, 3, 3, 3, 5, 0]) for _ in range(T)]
            entries = tts.prepare_script([fx["text"]], padding_between=SETTINGS["padding_between"])
            st = tts.machine.new_state(entries)
            ref = [tts.machine.process(t, st, sampled[t])[0] for t in range(T)]
            out = (C.c_int32 * T)()
            arr = (C.c_int32 * T)(*sampled)
            end = lib.kyh_test_fsm(eng, fx["text"].encode(), T, arr, out)
            n += 1
            if list(out) != ref or end != (st.end_step if st.end_step is not None else -1):
                bad += 1
        emit("fsm", {"n": n, "mismatch": bad})

    frames_rec = None
    if "backbone" in checks or "mimi" in checks:
        B = a.rows
        texts = [fx["text"] for fx in fixtures[:B]]
        lm = tts.lm
        rec_in, rec_x, rec_l = [], [], []
        orig = lm.forward_text

        def hooked(input_sequence, *args, **kw):
            out = orig(input_sequence, *args, **kw)
            rec_in.append(input_sequence[:, :, 0].to(torch.int32).cpu().numpy().copy())
            rec_x.append(out[0][:, 0].float().cpu().numpy().copy())
            rec_l.append(out[1][:, 0, 0].float().cpu().numpy().copy())
            return out
        lm.forward_text = hooked
        torch.manual_seed(1234)
        entries = [tts.prepare_script([t], padding_between=SETTINGS["padding_between"]) for t in texts]
        cond = tts.make_condition_attributes(
            [Path(a.assets) / "voices" / ("expresso/ex03-ex01_happy_001_channel1_334s.wav" + tts.voice_suffix)],
            cfg_coef=SETTINGS["cfg_coef"])
        res = tts.generate(entries, [cond] * B)
        lm.forward_text = orig
        frames_rec = res.frames
        T = len(rec_in)

    if "backbone" in checks:
        inp = np.ascontiguousarray(np.stack(rec_in, 0).astype(np.int32))  # [T][B][33]
        xo = np.zeros((T, B, 2048), np.float32)
        lg = np.zeros((T, B, 8000), np.float32)
        t0 = time.time()
        rc = lib.kyh_test_backbone(eng, B, T, inp.ctypes.data, xo.ctypes.data, lg.ctypes.data)
        if rc != 0:
            raise SystemExit("kyh_test_backbone failed: %s" % lib.kyh_last_error(eng))
        rx = np.stack(rec_x, 0)
        rl = np.stack(rec_l, 0)
        dx = np.abs(xo - rx)
        dl = np.abs(lg - rl)
        agree = float((lg.argmax(-1) == rl.argmax(-1)).mean())
        # batch invariance: row 0 alone
        xo1 = np.zeros((T, 1, 2048), np.float32)
        lg1 = np.zeros((T, 1, 8000), np.float32)
        inp1 = np.ascontiguousarray(inp[:, :1])
        lib.kyh_test_backbone(eng, 1, T, inp1.ctypes.data, xo1.ctypes.data, lg1.ctypes.data)
        inv = bool(np.array_equal(xo1[:, 0], xo[:, 0]) and np.array_equal(lg1[:, 0], lg[:, 0]))
        cos = float((xo * rx).sum() / (np.linalg.norm(xo) * np.linalg.norm(rx)))
        # pacing bias: P(word) vs P(pad) (the state machine maps every other token to pad) under temp 0.6
        def pword(L):
            z = (L - L.max(-1, keepdims=True)) / 0.6
            p = np.exp(z)
            return p[..., 0] / p.sum(-1)
        pw_o, pw_r = pword(lg), pword(rl)
        pacing = {"pword_ours": float(pw_o.mean()), "pword_ref": float(pw_r.mean()),
                  "dpword_mean": float((pw_o - pw_r).mean()), "dlogit_word_minus_pad": float(
                      ((lg[..., 0] - lg[..., 3]) - (rl[..., 0] - rl[..., 3])).mean())}
        emit("backbone", {"T": T, "B": B, "xo_max_abs": float(dx.max()), "xo_mean_abs": float(dx.mean()),
                          "xo_ref_mean_abs": float(np.abs(rx).mean()), "xo_cos": cos,
                          "logit_max_abs": float(dl.max()), "logit_mean_abs": float(dl.mean()),
                          "text_argmax_agree": agree, "batch_invariant_row0": inv, "s": round(time.time() - t0, 1),
                          "pacing": pacing})

    if "mimi" in checks:
        B = a.rows
        fr = [f for f in frames_rec if (f != -1).all()]
        fr = frames_rec[tts.delay_steps:]
        codes = np.stack([f[:, 1:, 0].to(torch.int32).cpu().numpy() for f in fr], 0)  # [T][B][32]
        codes = np.clip(codes, 0, None)
        T = codes.shape[0]
        ref = []
        mimi = tts.mimi
        with mimi.streaming(B):
            for t in range(T):
                pcm = mimi.decode(torch.from_numpy(codes[t]).long().cuda()[:, :, None])
                ref.append(pcm[:, 0].float().cpu().numpy())
        ref = np.stack(ref, 0)  # [T][B][1920]
        ours = np.zeros((T, B, 1920), np.float32)
        codes = np.ascontiguousarray(codes)
        rc = lib.kyh_test_mimi(eng, B, T, codes.ctypes.data, ours.ctypes.data)
        if rc != 0:
            raise SystemExit("kyh_test_mimi failed: %s" % lib.kyh_last_error(eng))
        d = np.abs(ours - ref)
        ours1 = np.zeros((T, 1, 1920), np.float32)
        codes1 = np.ascontiguousarray(codes[:, :1])  # keep a reference: ctypes gets a raw pointer
        lib.kyh_test_mimi(eng, 1, T, codes1.ctypes.data, ours1.ctypes.data)
        snr = float(10 * np.log10((ref ** 2).sum() / max(((ours - ref) ** 2).sum(), 1e-30)))
        emit("mimi", {"T": T, "B": B, "max_abs": float(d.max()), "mean_abs": float(d.mean()), "snr_db": snr,
                      "ref_rms": float(np.sqrt((ref ** 2).mean())),
                      "batch_invariant_row0": bool(np.array_equal(ours1[:, 0], ours[:, 0]))})

    lib.kyh_destroy(eng)
    Path(a.out).write_text(json.dumps(results, indent=1))
    print("PARITY_DONE")


if __name__ == "__main__":
    main()
