"""In-process S0 timing of the native engine (no HTTP): mean / median wall ms per vci_transcribe call over the first
N pool fixtures at batch sizes B (CUDA-synchronous calls, perf_counter). For A/B kernel screens on one host only.

  python bench_native.py --lib L --pack P --pool /work/pool/speed.jsonl --n 200 --batch 1,16 [--math 0] [--search 1]
"""
import argparse
import json
import statistics
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from mm_native import Native  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--lib', required=True)
    ap.add_argument('--pack', required=True)
    ap.add_argument('--pool', default='/work/pool/speed.jsonl')
    ap.add_argument('--n', type=int, default=200)
    ap.add_argument('--batch', default='1,16')
    ap.add_argument('--math', type=int, default=0)
    ap.add_argument('--search', type=int, default=0)
    ap.add_argument('--fixed-rows', type=int, default=0)
    ap.add_argument('--decoding', default='ctc')
    ap.add_argument('--algo-cache', default='')
    ap.add_argument('--label', default='')
    a = ap.parse_args()
    import soundfile as sf
    rows = [json.loads(l) for l in Path(a.pool).read_text(encoding='utf-8').splitlines()][:a.n]
    pcms = [sf.read(r['audio_path'], dtype='int16')[0].astype(np.float32) / 32768 for r in rows]
    langs = [r['language'] for r in rows]
    t0 = time.perf_counter()
    eng = Native(a.lib, a.pack, math=a.math, fixed_rows=a.fixed_rows, gemm_search=a.search, algo_cache=a.algo_cache)
    eng.pretune(4096)
    load_s = time.perf_counter() - t0
    out = {'label': a.label, 'math': a.math, 'search': a.search, 'fixed_rows': a.fixed_rows, 'load_s': round(load_s, 2)}
    for b in [int(x) for x in a.batch.split(',')]:
        for warm in (True, False):
            ts = []
            for i in range(0, len(pcms), b):
                t = time.perf_counter()
                eng.transcribe(pcms[i:i + b], langs[i:i + b], a.decoding)
                ts.append((time.perf_counter() - t) * 1e3)
        out[f'b{b}'] = {'mean_ms': round(statistics.mean(ts), 3), 'median_ms': round(statistics.median(ts), 3),
                        'per_request_ms': round(sum(ts) / len(pcms), 3), 'calls': len(ts)}
    out['stats'] = eng.stats()
    print(json.dumps(out))


if __name__ == '__main__':
    main()
