#!/usr/bin/env python3
"""Production check: is a request's PCM identical at batch 1 vs inside
batches of 4/16/64, and across two runs? Reports per-batch-size byte equality of the int16 PCM and max float diff.
Exits 1 if the audio is more than rounding away from KK_CONV=tile, which keeps each weight's uploaded layout (see `once` in kokoro_hip.cpp)."""
import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from kokoro_vc import Engine, FrontEnd  # noqa: E402


def pcm16(a):
    return np.clip(np.rint(a.astype(np.float64) * 32768), -32768, 32767).astype('<i2')


def snr_db(ref, x):
    ref, x = ref.astype(np.float64), x.astype(np.float64)
    return float(10 * np.log10(np.sum(ref ** 2) / max(np.sum((ref - x) ** 2), 1e-20)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--assets', required=True)
    ap.add_argument('--weights', required=True)
    ap.add_argument('--lib', required=True)
    ap.add_argument('--fixtures', required=True)
    a = ap.parse_args()
    fe = FrontEnd(a.assets)
    os.environ.pop('KK_CONV', None)
    os.environ.pop('KK_GEMM', None)
    eng = Engine(a.lib, a.weights, arena_mb=12288)
    texts = [json.loads(l)['text'] for l in open(a.fixtures) if l.strip()][:64]
    reqs = [(ids, ref, 1.0, 1000 + i) for i, t in enumerate(texts) for _, ids, ref in fe.segments(t)][:64]
    solo = [eng.synth([r])[0][0] for r in reqs[:4]]
    solo2 = [eng.synth([r])[0][0] for r in reqs[:4]]
    res = {'repeat_b1_identical': all(np.array_equal(pcm16(x), pcm16(y)) for x, y in zip(solo, solo2))}
    for b in (4, 16, 64):
        out = eng.synth(reqs[:b])
        eq = [np.array_equal(pcm16(solo[i]), pcm16(out[i][0])) for i in range(4)]
        md = [float(np.max(np.abs(solo[i] - out[i][0]))) if len(solo[i]) == len(out[i][0]) else None for i in range(4)]
        res[f'b{b}'] = {'pcm16_identical_to_b1': eq, 'max_float_diff': md}
    # By default a transposed weight is written over the uploaded one, so a 2-D weight that a kernel reads as stored and
    # not_linear leaves out changes the audio without an error. The engine with both layouts is the known-good answer.
    got = eng.synth(reqs)
    os.environ['KK_CONV'] = 'tile'
    ref = Engine(a.lib, a.weights, arena_mb=64).synth(reqs)
    # tile rounds differently (31 dB or more over 24 prompts); an overwritten weight gives noise (-1 dB, te.emb).
    res['min_snr_db_vs_tile'] = round(min(snr_db(y, x) if len(x) == len(y) else -99.0 for (x, _), (y, _) in zip(got, ref)), 1)
    print(json.dumps(res, indent=1))
    if res['min_snr_db_vs_tile'] < 20:
        sys.exit('FAIL: audio differs from KK_CONV=tile; a weight is probably missing from not_linear')


if __name__ == '__main__':
    main()
