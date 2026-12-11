#!/usr/bin/env python3
"""Reference capture for parity: run the unmodified publisher Mithi (mithi_tts.Mithi.synthesize, fp32 CPU) on fixtures
and keep, per fixture, the PCM s16le exactly as the board transport converts it (clip(rint(x * 32768))) plus the
writer's dec_ids and codes of every piece (post edge clamp, as decode() sees them).

usage: ref_capture.py --assets assets/mithi --fixtures F.jsonl --out DIR [--first N] [--seed S] [--threads T]
       [--codes-only]   (writer codes only: skips the decoder; for >= 1,000-sentence code-identity sets)
"""
import argparse
import json
import os
import sys
import time

import numpy as np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--assets", required=True)
    ap.add_argument("--fixtures", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--first", type=int, default=0)
    ap.add_argument("--skip", type=int, default=0)
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--threads", type=int, default=1)
    ap.add_argument("--voice", default="charvi")
    ap.add_argument("--lang", default="en")
    ap.add_argument("--codes-only", action="store_true")
    a = ap.parse_args()
    import torch
    torch.set_num_threads(a.threads)
    sys.path.insert(0, a.assets)
    from mithi_tts import Mithi
    m = Mithi(a.assets, device="cpu")
    os.makedirs(a.out, exist_ok=True)
    rows = [json.loads(l) for l in open(a.fixtures) if l.strip()][a.skip:]
    if a.first:
        rows = rows[:a.first]
    cap = []
    orig = m.writer.sample

    def sample(*args, **kw):
        out = orig(*args, **kw)
        cap.append(out)   # codes tensor is clamped in place by synth_sentence afterwards: read it later
        if a.codes_only:
            raise StopIteration
        return out

    m.writer.sample = sample
    for r in rows:
        fid = r.get("id")
        text = r.get("text", r.get("input"))
        seed = a.seed if a.seed is not None else r.get("seed", 0)
        lang = r.get("language", r.get("lang", a.lang))
        cap.clear()
        t0 = time.perf_counter()
        if a.codes_only:
            pieces = m.split(text, lang)
            for p in pieces:
                try:
                    m.synth_sentence(p, lang, a.voice, seed)
                except StopIteration:
                    pass
            for d, c in cap:   # apply the edge clamp synth_sentence would apply
                c[[0, -1], 0] = c[[0, -1], 0].clamp(max=m.settings["edge_max"])
            audio = None
        else:
            audio = m.synthesize(text, lang=lang, voice=a.voice, seed=seed)
        dt = time.perf_counter() - t0
        rec = {"id": fid, "dec_ids": [d.tolist() for d, _ in cap], "codes": [c.tolist() for _, c in cap], "s": dt}
        json.dump(rec, open(os.path.join(a.out, f"{fid}.codes.json"), "w"))
        if audio is not None:
            pcm = np.clip(np.rint(np.asarray(audio, np.float64) * 32768), -32768, 32767).astype("<i2")
            pcm.tofile(os.path.join(a.out, f"{fid}.pcm"))
        print(json.dumps({"id": fid, "s": round(dt, 3), "pieces": len(cap), "samples": None if audio is None else len(audio)}), flush=True)


if __name__ == "__main__":
    main()
