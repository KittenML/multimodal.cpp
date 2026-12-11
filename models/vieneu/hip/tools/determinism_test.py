"""vieneu-hip batching/determinism gate: the same text + seed must give
the same codes and the same PCM bytes at B = 1, 16 and 64 (other rows in flight) and across fresh processes.
Runs the C++ engine directly (libvnh.so, vnh_synth from client threads; prompts from the vendor front end).

  python determinism_test.py --lib L --pack P --model-dir D --out o.json [--compare previous.json]
"""
import argparse, ctypes, hashlib, json, sys, threading
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from bench_direct import build_rows  # noqa: E402
from parity import lib_open, ptr  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--lib', required=True); ap.add_argument('--pack', required=True); ap.add_argument('--model-dir', required=True)
    ap.add_argument('--source', default='work/vn/code'); ap.add_argument('--fixtures', default='work/vn/lane/vieneu-300.jsonl')
    ap.add_argument('--n', type=int, default=16); ap.add_argument('--out', required=True); ap.add_argument('--compare', default='')
    a = ap.parse_args()
    fx = [json.loads(l) for l in Path(a.fixtures).read_text().splitlines()[:a.n + 48]]
    from safetensors import safe_open
    with safe_open(a.pack, 'pt') as f:
        voices = json.loads(f.metadata().get('voices', '[]'))
    vcodes = [int(c) for fr in voices[0].get('ref_codes', []) for c in fr]
    prompts = build_rows([x['text'] for x in fx], a.source, a.model_dir, vcodes)
    L = lib_open(a.lib)
    err = ctypes.create_string_buffer(512)
    h = L.vnh_open(a.pack.encode(), 64, 1024, 1, 0, 0, err, 512)
    assert h, err.value.decode()
    maxs = 300 * 3840

    def one(i, seed, out):
        rows, cap = prompts[i]
        pcm = np.zeros(maxs, np.float32); codes = np.zeros((300, 16), np.int32)
        ns = ctypes.c_int(0); tf = ctypes.c_double(0); tt = ctypes.c_double(0)
        fr = L.vnh_synth(h, ptr(rows), rows.shape[0], 0, 0.8, 25, 0.95, 1.2, seed, cap, ptr(pcm), maxs, ctypes.byref(ns),
                         ptr(codes), 300, ctypes.byref(tf), ctypes.byref(tt))
        out[i] = (fr, hashlib.sha256(codes[:max(fr, 0)].tobytes()).hexdigest(), hashlib.sha256(pcm[:ns.value].tobytes()).hexdigest(), ns.value)

    def run(idx, extra):
        out = {}
        ths = [threading.Thread(target=one, args=(i, 7000 + i, out)) for i in idx + extra]
        for t in ths: t.start()
        for t in ths: t.join()
        return out
    base = list(range(a.n))
    res = {'b1': {}, 'b16': {}, 'b64': {}}
    for i in base:   # B = 1: one at a time
        res['b1'].update(run([i], []))
    res['b16'] = run(base, [])
    res['b64'] = run(base, list(range(a.n, a.n + 48)))
    summ = {}
    for k in ('b16', 'b64'):
        summ[k] = {'codes_equal': sum(res[k][i][1] == res['b1'][i][1] for i in base),
                   'pcm_equal': sum(res[k][i][2] == res['b1'][i][2] for i in base), 'n': len(base)}
    out = {'summary': summ, 'b1': {str(i): res['b1'][i] for i in base}}
    if a.compare:
        prev = json.loads(Path(a.compare).read_text())['b1']
        out['cross_process'] = {'codes_equal': sum(prev[str(i)][1] == res['b1'][i][1] for i in base),
                                'pcm_equal': sum(prev[str(i)][2] == res['b1'][i][2] for i in base), 'n': len(base)}
    print(json.dumps({k: v for k, v in out.items() if k != 'b1'}), flush=True)
    L.vnh_close(h)
    Path(a.out).write_text(json.dumps(out, indent=1))


if __name__ == '__main__':
    main()
