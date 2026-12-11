"""Parity gates for the native HIP Chatterbox Turbo backend against the pinned reference (run on the XTX host in the
reference environment; never on the laptop).

  text   : punc_norm + tokenizer ids, native vs reference, over every fixture file given (exact match required)
  render : S3Gen render with the reference's own random draws injected: encoder mu, mel, f0, PCM vs reference
           (plus a source-injected HiFT check that isolates the vocoder from SineGen's fp32 cumsum)
  t3     : pack-loaded T3 tokens alone vs inside batches of 16 / 64 (batch invariance) and vs the reference engine
           fed the reference's own weight tensors (same bytes)

usage: python parity.py --assets assets/turbo --pack .../turbo.vcpack --lib .../libturbo_hip_dev.so
          {text,render,t3} [--fixtures a.jsonl b.jsonl] --out result.json
"""
from __future__ import annotations

import argparse
import ctypes
import json
import math
import time
from pathlib import Path

import numpy as np


def load_dev(lib_path, pack, renderers=1, slots=64, kv_mb=6144.0, graphs=1):
    lib = ctypes.CDLL(str(lib_path))
    vp, i, f, d, u64 = ctypes.c_void_p, ctypes.c_int, ctypes.c_float, ctypes.c_double, ctypes.c_uint64
    ip, fp = ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_float)
    lib.tthd_open.restype = vp
    lib.tthd_open.argtypes = [ctypes.c_char_p, i, i, d, i, ctypes.c_char_p, i]
    lib.tthd_close.argtypes = [vp]
    lib.tthd_last_error.restype = ctypes.c_char_p
    lib.tthd_punc_norm.argtypes = [ctypes.c_char_p, ctypes.c_char_p, i]
    lib.tthd_encode.argtypes = [vp, ctypes.c_char_p, ip, i]
    lib.tthd_t3_generate.argtypes = [vp, i, ip, ip, ctypes.POINTER(u64), f, i, f, f, i, ip, ip, i,
                                     ctypes.POINTER(d)]
    lib.tthd_render.argtypes = [vp, i, ip, i, u64, fp, fp, fp, fp, fp, i, fp, fp, fp, fp]
    lib.tthd_prompt_tokens.argtypes = [vp]
    lib.tthd_perth.argtypes = [vp, fp, i, fp, i]
    err = ctypes.create_string_buffer(512)
    h = lib.tthd_open(str(pack).encode(), renderers, slots, kv_mb, graphs, err, 512)
    if not h:
        raise RuntimeError(err.value.decode())
    return lib, h


def fptr(a):
    return None if a is None else a.ctypes.data_as(ctypes.POINTER(ctypes.c_float))


def iptr(a):
    return a.ctypes.data_as(ctypes.POINTER(ctypes.c_int))


def rel(a, b):
    a = np.asarray(a, np.float64).ravel()
    b = np.asarray(b, np.float64).ravel()
    n = min(a.size, b.size)
    a, b = a[:n], b[:n]
    return float(np.linalg.norm(a - b) / max(np.linalg.norm(b), 1e-30))


def snr_db(x, ref):
    x = np.asarray(x, np.float64).ravel()
    ref = np.asarray(ref, np.float64).ravel()
    n = min(x.size, ref.size)
    e = np.sum((x[:n] - ref[:n]) ** 2)
    return float(10 * math.log10(max(np.sum(ref[:n] ** 2), 1e-30) / max(e, 1e-30)))


def cmd_text(a, lib, h):
    from chatterbox.tts_turbo import punc_norm
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(a.assets)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    texts = []
    for fx in a.fixtures:
        for line in Path(fx).read_text().splitlines():
            if line.strip():
                texts.append(json.loads(line)["text"])
    extra = ["", " ", "hello", "  leading and   multiple   spaces ", "It's 3:45 — we'll see… “ok”",
             "[laugh] that was funny [chuckle]", "café naïve résumé", "école", "x"*3000,
             "Numbers 1,234.56 and 7th, 1990s!", "Tabs\tand\nnewlines\r\n", "emoji \U0001F600 ok", "½ cup"]
    texts += extra
    out = ctypes.create_string_buffer(1 << 20)
    buf = np.zeros(1 << 16, dtype=np.int32)
    n_norm = n_tok = 0
    bad = []
    for t in texts:
        ref_n = punc_norm(t)
        k = lib.tthd_punc_norm(t.encode(), out, len(out))
        ours_n = out.value.decode() if k >= 0 else None
        if ours_n == ref_n:
            n_norm += 1
        elif len(bad) < 20:
            bad.append({"kind": "punc_norm", "text": t[:200], "ref": ref_n[:200], "ours": (ours_n or "")[:200]})
        ref_ids = tok(ref_n, return_tensors="np", padding=True, truncation=True).input_ids[0].tolist()
        k = lib.tthd_encode(h, ref_n.encode(), iptr(buf), buf.size)
        ours_ids = buf[:k].tolist() if k >= 0 else None
        if ours_ids == ref_ids:
            n_tok += 1
        elif len(bad) < 40:
            bad.append({"kind": "tokens", "text": ref_n[:200], "ref": ref_ids[:60], "ours": (ours_ids or [])[:60]})
    return {"texts": len(texts), "punc_norm_equal": n_norm, "tokens_equal": n_tok, "mismatches": bad,
            "pass": n_norm == len(texts) and n_tok == len(texts)}


def cmd_render(a, lib, h):
    import torch
    from chatterbox.tts_turbo import ChatterboxTurboTTS, punc_norm
    from chatterbox.models.s3gen.const import S3GEN_SIL
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    m = ChatterboxTurboTTS.from_local(a.assets, device="cuda")
    s3 = m.s3gen
    texts = [json.loads(l)["text"] for l in Path(a.fixtures[0]).read_text().splitlines() if l.strip()][: a.n]
    results = []
    rec = {}
    orig_randn, orig_randn_like = torch.randn, torch.randn_like
    orig_sample = torch.distributions.Uniform.sample

    def randn(*args, **kw):
        t = orig_randn(*args, **kw)
        rec.setdefault("randn", []).append(t.detach().float().cpu().numpy().copy())
        return t

    def randn_like(x, *args, **kw):
        t = orig_randn_like(x, *args, **kw)
        rec.setdefault("randn_like", []).append(t.detach().float().cpu().numpy().copy())
        return t

    def sample(self, *args, **kw):
        t = orig_sample(self, *args, **kw)
        rec.setdefault("uniform", []).append(t.detach().float().cpu().numpy().copy())
        return t

    hooks = {}
    hk = [s3.flow.encoder_proj.register_forward_hook(lambda mod, i, o: hooks.__setitem__("mu", o.detach().float().cpu().numpy())),
          s3.mel2wav.f0_predictor.register_forward_hook(lambda mod, i, o: hooks.__setitem__("f0", o.detach().float().cpu().numpy())),
          s3.mel2wav.m_source.register_forward_hook(lambda mod, i, o: hooks.__setitem__("src", o[0].detach().float().cpu().numpy()))]
    P = lib.tthd_prompt_tokens(h)
    for idx, text in enumerate(texts):
        torch.manual_seed(1000 + idx)
        with torch.inference_mode():
            ids = m.tokenizer(punc_norm(text), return_tensors="pt", padding=True, truncation=True).input_ids.to("cuda")
            sp = m.t3.inference_turbo(t3_cond=m.conds.t3, text_tokens=ids, temperature=0.8, top_k=1000, top_p=0.95,
                                      repetition_penalty=1.2)
        sp = sp[sp < 6561]
        toks = sp.detach().cpu().numpy().astype(np.int32)
        rec.clear()
        hooks.clear()
        torch.randn, torch.randn_like = randn, randn_like
        torch.distributions.Uniform.sample = sample
        try:
            torch.manual_seed(77 + idx)
            with torch.inference_mode():
                stoks = torch.cat([sp.to("cuda"), torch.tensor([S3GEN_SIL] * 3, device="cuda")]).long()
                t0 = time.perf_counter()
                wav_ref, _ = s3.inference(speech_tokens=stoks, ref_dict=m.conds.gen, n_cfm_timesteps=2)
                torch.cuda.synchronize()
                ref_ms = (time.perf_counter() - t0) * 1e3
                mel_ref = s3.flow_inference  # noqa (keeps attribute lookups identical)
        finally:
            torch.randn, torch.randn_like = orig_randn, orig_randn_like
            torch.distributions.Uniform.sample = orig_sample
        wav_ref = wav_ref.squeeze(0).float().cpu().numpy()
        n = len(toks)
        Tg = 2 * (n + 3)
        Tm = 2 * P + Tg
        L = Tg * 480
        noise_gen = rec["randn"][0]            # flow_inference: (1, 80, Tg)
        z_full = rec["randn_like"][0]          # decoder: randn_like(mu) (1, 80, Tm)
        z = z_full.copy()
        z[..., Tm - Tg:] = noise_gen
        z_tm = np.ascontiguousarray(z[0].T.astype(np.float32))            # [Tm][80]
        phase = rec["uniform"][0].reshape(-1).astype(np.float32).copy()   # (1, 9, 1)
        phase[0] = 0.0
        sine_noise = np.ascontiguousarray(rec["randn_like"][1].reshape(9, L).astype(np.float32))
        src_ref = np.ascontiguousarray(hooks["src"].reshape(-1).astype(np.float32))
        mu_ref = hooks["mu"][0]                                           # (Tm, 80)
        f0_ref = hooks["f0"].reshape(-1)
        wav = np.zeros(L + 16, np.float32)
        mel = np.zeros((Tg, 80), np.float32)
        mu = np.zeros((Tm, 80), np.float32)
        f0 = np.zeros(Tg, np.float32)
        tm = np.zeros(4, np.float32)
        k = lib.tthd_render(h, 0, iptr(toks), n, 1, fptr(z_tm), fptr(phase), fptr(sine_noise), None, fptr(wav),
                            wav.size, fptr(mel), fptr(mu), fptr(f0), fptr(tm))
        if k < 0:
            raise RuntimeError(lib.tthd_last_error().decode())
        wav_ours = wav[:k].copy()
        # source-injected (vocoder only)
        k2 = lib.tthd_render(h, 0, iptr(toks), n, 1, fptr(z_tm), None, None, fptr(src_ref), fptr(wav), wav.size,
                             None, None, None, None)
        wav_src = wav[:k2].copy()
        # own noise (production path), timing only
        tm2 = np.zeros(4, np.float32)
        lib.tthd_render(h, 0, iptr(toks), n, 1234, None, None, None, None, fptr(wav), wav.size, None, None, None,
                        fptr(tm2))
        # Perth: same pre-mark input through the reference and the native marker
        wm_ref = m.watermarker.apply_watermark(wav_ref.copy(), sample_rate=24000)
        wm_buf = np.zeros(wav_ref.size + 4096, np.float32)
        t0 = time.perf_counter()
        kw = lib.tthd_perth(h, fptr(np.ascontiguousarray(wav_ref)), wav_ref.size, fptr(wm_buf), wm_buf.size)
        perth_ms = (time.perf_counter() - t0) * 1e3
        wm_ours = wm_buf[:kw].copy()
        det = {k: float(np.mean(m.watermarker.get_watermark(v, sample_rate=24000)))
               for k, v in (("ref_marked", wm_ref), ("ours_marked", wm_ours), ("unmarked", wav_ref))}
        r = {"text_idx": idx, "tokens": n, "Tm": Tm, "samples_ref": int(wav_ref.size), "samples_ours": int(k),
             "perth_len_ref": int(wm_ref.size), "perth_len_ours": int(kw),
             "perth_snr_vs_ref_db": snr_db(wm_ours, wm_ref), "perth_mark_snr_db": snr_db(wm_ref, wav_ref),
             "perth_detect": det, "perth_ms": perth_ms,
             "mu_rel": rel(mu, mu_ref), "f0_rel": rel(f0, f0_ref),
             "wav_snr_db": snr_db(wav_ours, wav_ref), "wav_src_injected_snr_db": snr_db(wav_src, wav_ref),
             "wav_maxabs": float(np.max(np.abs(wav_ours[: wav_ref.size] - wav_ref[: wav_ours.size]))),
             "ref_ms": ref_ms, "ours_ms": [float(x) for x in tm2]}
        results.append(r)
        print(json.dumps(r), flush=True)
        if a.dump and idx < 3:
            np.savez_compressed(Path(a.out).with_suffix(f".{idx}.npz"), wav_ref=wav_ref, wav_ours=wav_ours,
                                wav_src=wav_src, mel_ours=mel, mu_ref=mu_ref, mu=mu)
    for x in hk:
        x.remove()
    worst = {k: (min if "snr" in k else max)(r[k] for r in results) for k in
             ("mu_rel", "f0_rel", "wav_snr_db", "wav_src_injected_snr_db", "perth_snr_vs_ref_db")}
    return {"n": len(results), "rows": results, "worst": worst}


def cmd_t3(a, lib, h):
    from transformers import AutoTokenizer
    from chatterbox.tts_turbo import punc_norm
    tok = AutoTokenizer.from_pretrained(a.assets)
    texts = [json.loads(l)["text"] for l in Path(a.fixtures[0]).read_text().splitlines() if l.strip()][:64]
    ids = [tok(punc_norm(t), return_tensors="np").input_ids[0].astype(np.int32) for t in texts]
    cap = 1100

    def gen(sel, seeds):
        tx = np.concatenate([ids[i] for i in sel]).astype(np.int32)
        lens = np.array([len(ids[i]) for i in sel], np.int32)
        sd = (ctypes.c_uint64 * len(sel))(*seeds)
        out = np.zeros(len(sel) * cap, np.int32)
        ol = np.zeros(len(sel), np.int32)
        ms = ctypes.c_double(0)
        rc = lib.tthd_t3_generate(h, len(sel), iptr(tx), iptr(lens), sd, 0.8, 1000, 0.95, 1.2, 1001, iptr(out),
                                  iptr(ol), cap, ctypes.byref(ms))
        if rc < 0:
            raise RuntimeError(lib.tthd_last_error().decode())
        return [out[i * cap: i * cap + ol[i]].tolist() for i in range(len(sel))], ms.value

    seeds = [5000 + i for i in range(64)]
    alone = [gen([i], [seeds[i]])[0][0] for i in range(16)]
    b16, ms16 = gen(list(range(16)), seeds[:16])
    b64, ms64 = gen(list(range(64)), seeds)
    eq16 = sum(alone[i] == b16[i] for i in range(16))
    eq64 = sum(alone[i] == b64[i] for i in range(16))
    again = gen([0], [seeds[0]])[0][0]
    res = {"alone_vs_b16_equal": eq16, "alone_vs_b64_equal": eq64, "repeat_equal": again == alone[0],
           "b64_ms": ms64, "b64_tokens": int(sum(len(x) for x in b64)), "b16_ms": ms16,
           "mean_tokens": float(np.mean([len(x) for x in b64]))}
    if a.hybrid_lib:
        import sys
        import torch
        sys.path.insert(0, str(Path(__file__).resolve().parent / "hybrid"))
        from mm_turbo import T3Engine  # Reference engine fed the reference's own tensors
        from chatterbox.tts_turbo import ChatterboxTurboTTS
        m = ChatterboxTurboTTS.from_local(a.assets, device="cuda")
        eng = T3Engine(a.hybrid_lib, m.t3, m.conds.t3, max_slots=16, kv_budget_mb=2048)
        L = eng.lib
        same = 0
        for i in range(8):
            t = (ctypes.c_int * len(ids[i]))(*ids[i].tolist())
            assert L.t3_admit(eng.h, 0, t, len(ids[i]), 0.8, 1000, 0.95, 1.2, seeds[i], 1001) == 0
            out = (ctypes.c_int * 48)()
            toks = []
            while True:
                n = L.t3_step(eng.h, out, 16)
                done = False
                for k in range(n):
                    if out[3 * k] == 0:
                        if out[3 * k + 1] >= 0:
                            toks.append(out[3 * k + 1])
                        done = done or out[3 * k + 2] != 0
                if done:
                    break
            L.t3_release(eng.h, 0)
            same += toks == alone[i]
        res["hybrid_engine_equal"] = same
        res["hybrid_n"] = 8
        del torch
    res["pass"] = eq16 == 16 and eq64 == 16 and res["repeat_equal"]
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["text", "render", "t3"])
    ap.add_argument("--assets", required=True)
    ap.add_argument("--pack", required=True)
    ap.add_argument("--lib", required=True)
    ap.add_argument("--fixtures", nargs="+", default=["reference/fixtures/quality-en-v1.jsonl"])
    ap.add_argument("--n", type=int, default=6)
    ap.add_argument("--hybrid-lib", default=None)
    ap.add_argument("--dump", action="store_true")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    lib, h = load_dev(a.lib, a.pack, renderers=1 if a.cmd == "render" else 0, slots=64 if a.cmd == "t3" else 0)
    res = {"text": cmd_text, "render": cmd_render, "t3": cmd_t3}[a.cmd](a, lib, h)
    Path(a.out).write_text(json.dumps(res, indent=1))
    print(json.dumps({k: v for k, v in res.items() if k not in ("rows", "mismatches")}, indent=1))


if __name__ == "__main__":
    main()
