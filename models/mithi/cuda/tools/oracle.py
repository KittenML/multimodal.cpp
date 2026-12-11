"""Equivalence oracle for the Mithi lane runtime against the unmodified publisher reference (same process, GPU).

  sampler : the noise-table sampler vs torch.multinomial draws after manual_seed (must be 100% identical)
  writer  : batched KV-cached writer codes vs ProsodyWriter.sample() per sentence (code identity, draw count)
  pcm     : end-to-end engine audio vs Mithi.synthesize() (byte identity of PCM16, SNR, length)

Usage: python -m models.mithi.cuda.tools.oracle --assets DIR --fixtures FILE --n 64 --out result.json [--checks ...]
"""
from __future__ import annotations

import argparse
import json
import sys
import threading
import time

import numpy as np
import torch


def pcm16(a):
    return np.clip(np.rint(np.asarray(a, np.float64) * 32768), -32768, 32767).astype("<i2")


def snr_db(ref, x):
    n = min(len(ref), len(x))
    if n == 0:
        return None
    r, d = ref[:n].astype(np.float64), ref[:n].astype(np.float64) - x[:n].astype(np.float64)
    e = float((d * d).sum())
    return float("inf") if e == 0 else 10 * np.log10(float((r * r).sum()) / e)


def check_sampler(ref, bw, n_draws=3000):
    from mithi_tts.prosody import _sample
    tab = bw.noise.get(0)
    g = torch.Generator(device="cuda").manual_seed(1234)
    sizes = [64, 161, 129, 2]
    same = 0
    torch.manual_seed(0)
    logits = [torch.randn(sizes[j % 4], device="cuda", generator=g) * 3 for j in range(n_draws)]
    torch.manual_seed(0)
    ref_c = [_sample(z, 0.7, 1.0) for z in logits]
    off = torch.cuda.default_generators[0].get_offset()
    for j, z in enumerate(logits):
        p = torch.softmax(z / 0.7, -1)
        sp, idx = p.sort(descending=True)
        keep = sp.cumsum(-1) - sp < 1.0
        sp = sp * keep
        c = int(idx[((sp / sp.sum()) / tab[j, :z.shape[0]]).argmax()])
        same += c == ref_c[j]
    return {"draws": n_draws, "identical": same, "generator_offset_after": off, "expected_offset": 4 * n_draws}


@torch.no_grad()
def ref_writer(m, text, lang, voice, seed):
    """Mithi.synth_sentence() up to and including writer.sample(); returns codes and the generator offset."""
    from mithi_tts import frontend as fe
    from mithi_tts.prosody import WRITER_LANGS
    s, dev = m.settings, m.dev
    torch.manual_seed(seed)
    norm, ps = fe.phonemes(text, lang)
    ids = torch.LongTensor([0, *[i for i in map(m.vocab.get, ps) if i is not None], 0])
    words = fe.words_of(text, norm)
    tok_word, n_groups = fe.token_words(ids.tolist())
    if n_groups == len(words):
        wv, _ = m.text_enc.word_vectors(" ".join(words))
        tw = torch.tensor(tok_word)
        word_vec, has = wv[tw.clamp(min=0)][None], (tw >= 0)[None].to(dev)
    else:
        word_vec = torch.zeros(1, len(ids), m.text_enc.dim, device=dev)
        has = torch.zeros(1, len(ids), dtype=torch.bool, device=dev)
    x = ids[None].to(dev)
    spk = torch.tensor([m.voices.index(voice)], device=dev)
    H = m.writer.read(x, word_vec, has, spk, torch.tensor([WRITER_LANGS.index(lang)], device=dev),
                      torch.zeros_like(x, dtype=torch.bool))
    head_temp = {k: s["voicing_temp"] for k in ("voiced", "uv0", "uv1")}
    t0 = time.perf_counter()
    dec_ids, codes = m.writer.sample(H, ids, fe.PAUSE_IDS, temp=s["writer_temp"], top_p=s["writer_top_p"],
                                     head_temp=head_temp)
    torch.cuda.synchronize()
    return H, ids, dec_ids, codes, torch.cuda.default_generators[0].get_offset() // 4, time.perf_counter() - t0


def check_writer(m, bw, texts, lang="en", voice="charvi", seed=0, use_graph=True):
    refs = [ref_writer(m, t, lang, voice, seed) for t in texts]
    ws = torch.cuda.Stream()
    res = []
    for b0 in range(0, len(texts), bw.bmax):
        chunk = refs[b0:b0 + bw.bmax]
        with torch.cuda.stream(ws):
            for slot, (H, ids, *_rest) in enumerate(chunk):
                bw.admit(slot, H, ids, seed)
        ws.synchronize()
        B = len(chunk)
        t0 = time.perf_counter()
        steps = 0
        while bool(bw.active[:B].any()):
            tmax_now = int(bw.t[:B].max())
            from models.mithi.cuda.proto.runtime.writer import bucket_b, bucket_len
            bw.run(bucket_b(B), min(bucket_len(tmax_now + 5), bw.tmax), bucket_len(max(int(c[1].shape[0]) for c in chunk)),
                   4, ws, use_graph=use_graph)
            ws.synchronize()
            steps += 4
        wt = time.perf_counter() - t0
        for slot, (H, ids, dec_ids, codes, draws, rt) in enumerate(chunk):
            n = int(bw.t[slot])
            mi, mc = bw.collect(slot, n)
            mdraws = int(bw.jrng[slot]) - bw.slot_seed[slot][1]
            same = n == len(dec_ids) and torch.equal(mi, dec_ids) and torch.equal(mc, codes)
            first = None
            if not same:
                k = min(n, len(dec_ids))
                diff = [i for i in range(k) if not (mi[i] == dec_ids[i] and torch.equal(mc[i], codes[i]))]
                first = diff[0] if diff else k
            res.append({"len_ref": len(dec_ids), "len_vc": n, "identical": bool(same), "first_diff_token": first,
                        "draws_ref": draws, "draws_vc": mdraws, "ref_writer_s": rt, "batch_writer_s": wt, "batch": B,
                        "steps": steps})
        bw.active.zero_()
    return res


def check_pcm(m, eng, texts, lang="en", voice="charvi", seed=0):
    ref = []
    for t in texts:
        t0 = time.perf_counter()
        a = m.synthesize(t, lang=lang, voice=voice, seed=seed)
        torch.cuda.synchronize()
        ref.append((pcm16(a), time.perf_counter() - t0))
    outs, evs = [None] * len(texts), [threading.Event() for _ in texts]

    def cb(i):
        def done(r):
            outs[i] = r
            evs[i].set()
        return done
    t0 = time.perf_counter()
    for i, t in enumerate(texts):
        eng.submit(t, lang, voice, seed, cb(i))
    deadline = time.time() + 900
    for e in evs:
        e.wait(max(1, deadline - time.time()))
    wall = time.perf_counter() - t0
    rows = []
    for (r, rt), o in zip(ref, outs):
        if isinstance(o, Exception) or o is None:
            rows.append({"error": repr(o)})
            continue
        x = pcm16(o)
        rows.append({"samples_ref": len(r), "samples_vc": len(x), "byte_identical": bool(len(r) == len(x) and np.array_equal(r, x)),
                     "snr_db": snr_db(r, x), "max_abs_diff": int(np.abs(r[:min(len(r), len(x))].astype(np.int32) -
                                                                      x[:min(len(r), len(x))].astype(np.int32)).max()) if len(x) else None,
                     "ref_s": rt})
    return rows, wall


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--assets", required=True)
    ap.add_argument("--fixtures", required=True)
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--n", type=int, default=64)
    ap.add_argument("--checks", default="sampler,writer,pcm")
    ap.add_argument("--no-graph", action="store_true")
    ap.add_argument("--native-convs", default="")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    sys.path.insert(0, a.assets)
    from mithi_tts import Mithi
    texts = [json.loads(x)["text"] for x in open(a.fixtures).read().splitlines() if x.strip()][a.start:a.start + a.n]
    out = {"n": len(texts), "start": a.start, "fixtures": a.fixtures, "native_convs": a.native_convs}
    checks = a.checks.split(",")
    if "pcm" in checks:
        from models.mithi.cuda.proto.runtime.engine import Engine
        eng = Engine(a.assets, decoder_threads=2, use_graph=not a.no_graph,
                     native_convs=[p for p in a.native_convs.split(",") if p])
        bw = eng.bw
    else:
        from mithi_tts import frontend as fe
        from models.mithi.cuda.proto.runtime.writer import BatchedWriter
        eng = None
    m = Mithi(a.assets, device="cuda")      # untouched reference instance
    if eng is None:
        import os
        bw = BatchedWriter(m.writer, m.settings, fe.PAUSE_IDS, fe.BREATH_ID, torch.device("cuda"),
                           fused_heads=os.environ.get("MM_FUSED_HEADS", "0") == "1")
    if "sampler" in checks:
        out["sampler"] = check_sampler(m, bw)
        print(json.dumps({"sampler": out["sampler"]}), flush=True)
    if "writer" in checks and eng is None:
        w = check_writer(m, bw, texts, use_graph=not a.no_graph)
        out["writer_rows"] = w
        out["writer"] = {"sentences": len(w), "identical": sum(r["identical"] for r in w),
                         "draws_match": sum(r["draws_ref"] == r["draws_vc"] for r in w),
                         "ref_writer_ms_mean": 1000 * float(np.mean([r["ref_writer_s"] for r in w]))}
        print(json.dumps({"writer": out["writer"]}), flush=True)
    if "pcm" in checks:
        rows, wall = check_pcm(m, eng, texts)
        out["pcm_rows"] = rows
        ok = [r for r in rows if "error" not in r]
        out["pcm"] = {"clips": len(rows), "errors": len(rows) - len(ok), "byte_identical": sum(r["byte_identical"] for r in ok),
                      "same_length": sum(r["samples_ref"] == r["samples_vc"] for r in ok),
                      "snr_db_min_same_length": min([r["snr_db"] for r in ok if r["samples_ref"] == r["samples_vc"]] or [None]),
                      "engine_wall_s_all_at_once": wall, "ref_s_sum": sum(r["ref_s"] for r in ok), "stats": eng.stats}
        print(json.dumps({"pcm": out["pcm"]}), flush=True)
        eng.close()
    open(a.out, "w").write(json.dumps(out, indent=1, default=str))


if __name__ == "__main__":
    main()
