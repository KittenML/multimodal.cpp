#!/usr/bin/env python3
"""Reference Mithi.synthesize(text, lang, voice, seed) for text-level parity of the native phone engine.

For every {id, text, lang[, voice]} row: <out>/<id>.f32 (float32 audio exactly as Mithi.synthesize returns it, i.e.
pieces joined with 0.15 s silence and clipped) and one JSON line in <out>/ref.jsonl with the writer codes and
dec_ids of every piece (captured by wrapping ProsodyWriter.sample; computation unchanged), the pieces and the length.
Build host only (torch 2.8.0+cpu reference env).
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
    ap.add_argument("--inp", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--voice", default="charvi")
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--writer-only", action="store_true",
                    help="Writer codes only (the Kokoro text encoder / decoder are stubbed after sample())")
    a = ap.parse_args()
    import torch
    torch.set_num_threads(a.threads)
    sys.path.insert(0, a.assets)
    from mithi_tts import Mithi
    m = Mithi(a.assets, device="cpu")
    os.makedirs(a.out, exist_ok=True)
    trace = []
    orig = m.writer.sample

    def sample(*args, **kw):
        dec_ids, codes = orig(*args, **kw)
        trace.append({"dec_ids": [int(x) for x in dec_ids.tolist()], "codes": codes.tolist()})
        return dec_ids, codes
    m.writer.sample = sample
    if a.writer_only:   # skip the acoustic stages; synth_sentence still runs every front-end and writer step unchanged
        class _TE(torch.nn.Module):
            def forward(self, y, lens, mask):
                return torch.zeros(1, 512, y.shape[1])
        class _DEC(torch.nn.Module):
            def forward(self, h, f0, en, s):
                return torch.zeros(1, 1, 10)
        m.kokoro.text_encoder = _TE()
        m.kokoro.decoder = _DEC()
    with open(a.inp, encoding="utf-8") as f, open(os.path.join(a.out, "ref.jsonl"), "w", encoding="utf-8") as o:
        for line in f:
            if not line.strip():
                continue
            r = json.loads(line)
            trace.clear()
            t0 = time.time()
            audio = m.synthesize(r["text"], lang=r.get("lang", "en"), voice=r.get("voice", a.voice), seed=int(r.get("seed", 0)))
            if not a.writer_only:
                np.asarray(audio, np.float32).tofile(os.path.join(a.out, r["id"] + ".f32"))
            # edge clamp happens after sample(): apply it to the trace like synth_sentence does
            for t in trace:
                t["codes"][0][0] = min(t["codes"][0][0], m.settings["edge_max"])
                t["codes"][-1][0] = min(t["codes"][-1][0], m.settings["edge_max"])
                t["codes"] = [row[:12] for row in t["codes"]]
            o.write(json.dumps({"id": r["id"], "lang": r.get("lang", "en"), "n": int(len(audio)),
                                "pieces": m.split(r["text"], r.get("lang", "en")), "trace": trace,
                                "s": round(time.time() - t0, 3)}, ensure_ascii=False) + "\n")
            o.flush()


if __name__ == "__main__":
    main()
