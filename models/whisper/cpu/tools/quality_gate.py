#!/usr/bin/env python3
"""Whisper ASR quality gate (board rule: upper CI95 of candidate WER - OpenAI WER <= +0.5 pp, pooled).

  ref:   python quality_gate.py ref --pt large-v3-turbo.pt --fixtures evaluation.jsonl --limit 64 --out ref.jsonl
  gate:  python quality_gate.py gate --fixtures evaluation.jsonl --ref ref.jsonl --cand run/closed-c4/requests.jsonl [...]
Needs the board repo on PYTHONPATH (asr.common: words/edit_counts, NFKC-casefold normalisation).
Paired bootstrap over utterances (10,000 resamples, seed 0) of pooled WER difference; also transcript identity.
"""
import argparse
import json
import random
import sys
import wave

import numpy as np

from asr.common import edit_counts


def read_wav(p):
    with wave.open(str(p), "rb") as w:
        return np.frombuffer(w.readframes(w.getnframes()), dtype="<i2").astype(np.float32) / 32768


def cmd_ref(a):
    import torch
    import whisper
    torch.set_num_threads(a.threads)
    model = whisper.load_model(a.pt, device="cpu")
    rows = [json.loads(l) for l in open(a.fixtures) if l.strip()][: a.limit or None]
    with open(a.out, "w") as f:
        for r in rows:
            item = model.transcribe(read_wav(r["audio_path"]), language="en", task="transcribe", beam_size=5,
                                    temperature=0.0, condition_on_previous_text=False, fp16=False, verbose=None,
                                    word_timestamps=False, without_timestamps=True, compression_ratio_threshold=None,
                                    logprob_threshold=None, no_speech_threshold=None)
            f.write(json.dumps({"id": r["id"], "text": item["text"]}) + "\n")
            f.flush()


def load_texts(path):
    out = {}
    for l in open(path):
        if l.strip():
            d = json.loads(l)
            if d.get("text") is not None:
                out[d["id"]] = d["text"]
    return out


def cmd_gate(a):
    fx = {json.loads(l)["id"]: json.loads(l)["text"] for l in open(a.fixtures) if l.strip()}
    ref = load_texts(a.ref)
    res = {"ref": a.ref, "candidates": {}}
    for cpath in a.cand:
        cand = load_texts(cpath)
        ids = [i for i in ref if i in cand]
        rows = []
        for i in ids:
            er, ec = edit_counts(fx[i], ref[i]), edit_counts(fx[i], cand[i])
            rows.append((er["errors"], ec["errors"], er["reference_words"], ref[i] == cand[i], ref[i].strip() == cand[i].strip()))
        W = sum(r[2] for r in rows)
        d = (sum(r[1] for r in rows) - sum(r[0] for r in rows)) / W
        rng = random.Random(0)
        boots = []
        for _ in range(10000):
            s = [rows[rng.randrange(len(rows))] for _ in rows]
            w = sum(r[2] for r in s)
            boots.append((sum(r[1] for r in s) - sum(r[0] for r in s)) / w)
        boots.sort()
        lo, hi = boots[249], boots[9749]
        res["candidates"][cpath] = {"n": len(rows), "ref_wer": sum(r[0] for r in rows) / W, "cand_wer": sum(r[1] for r in rows) / W,
                                    "delta_pp": 100 * d, "ci95_pp": [100 * lo, 100 * hi],
                                    "identical_transcripts": sum(r[3] for r in rows), "identical_after_strip": sum(r[4] for r in rows),
                                    "gate_upper_le_0.5pp": "PASS" if 100 * hi <= 0.5 else "FAIL"}
    print(json.dumps(res, indent=1))


def main():
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    r = sp.add_parser("ref")
    r.add_argument("--pt", required=True); r.add_argument("--fixtures", required=True)
    r.add_argument("--limit", type=int, default=64); r.add_argument("--out", required=True)
    r.add_argument("--threads", type=int, default=5)
    g = sp.add_parser("gate")
    g.add_argument("--fixtures", required=True); g.add_argument("--ref", required=True)
    g.add_argument("--cand", nargs="+", required=True)
    a = ap.parse_args()
    return cmd_ref(a) if a.cmd == "ref" else cmd_gate(a)


if __name__ == "__main__":
    sys.exit(main())
