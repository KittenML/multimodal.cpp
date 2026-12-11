"""Byte-level batch invariance of the encoder output (production row "bytes identical at B = 1/16/64").

  python batch_invariance.py --lib libmm_indic.so --pack indic.safetensors --pool /work/pool/speed.jsonl \
      [--fixed-rows 512] --out bi.json

Native front end (vci_features) -> the same 64 requests encoded alone (B=1), in 4 batches of 16 and in 1 batch of 64
(vci_encode, varlen-packed). Reports, per batch size, how many requests' encoder rows are byte-identical to B=1 and
the max |diff|. fixed_rows > 0 pins one cuBLASLt algorithm per GEMM shape for every batch size.
"""
import argparse
import ctypes
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from mm_native import Native  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--lib', required=True)
    ap.add_argument('--pack', required=True)
    ap.add_argument('--pool', default='/work/pool/speed.jsonl')
    ap.add_argument('--fixed-rows', type=int, default=0)
    ap.add_argument('--math', type=int, default=0)
    ap.add_argument('--out', required=True)
    a = ap.parse_args()
    import soundfile as sf
    import torch
    eng = Native(a.lib, a.pack, math=a.math, fixed_rows=a.fixed_rows)
    eng.pretune(4096)
    L = eng.lib
    L.vci_encode.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.POINTER(ctypes.c_ulonglong),
                             ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_float), ctypes.c_int,
                             ctypes.c_char_p, ctypes.c_int]
    rows = [json.loads(l) for l in Path(a.pool).read_text(encoding='utf-8').splitlines()][:64]
    feats = []
    for r in rows:
        x = sf.read(r['audio_path'], dtype='int16')[0].astype(np.float32) / 32768
        feats.append(torch.from_numpy(np.ascontiguousarray(eng.features(x))).cuda())

    def enc_rows(T):
        for _ in range(3):
            T = (T - 1) // 2 + 1
        return T

    def encode(group):
        n = len(group)
        ptrs = (ctypes.c_ulonglong * n)(*[f.data_ptr() for f in group])
        Ts = (ctypes.c_int * n)(*[int(f.shape[-1]) for f in group])
        R = [enc_rows(int(f.shape[-1])) for f in group]
        buf = np.empty((sum(R), 1024), np.float32)
        err = ctypes.create_string_buffer(512)
        torch.cuda.synchronize()
        if L.vci_encode(eng.h, n, ptrs, Ts, buf.ctypes.data_as(ctypes.POINTER(ctypes.c_float)), sum(R), err, 512):
            raise RuntimeError(err.value.decode())
        out, o = [], 0
        for r in R:
            out.append(buf[o:o + r].copy())
            o += r
        return out
    base = [encode([f])[0] for f in feats]
    rep = {'fixed_rows': a.fixed_rows, 'math': a.math, 'n': len(feats)}
    for B in (16, 64):
        got = []
        for i in range(0, len(feats), B):
            got += encode(feats[i:i + B])
        same = sum(g.tobytes() == b.tobytes() for g, b in zip(got, base))
        mx = max(float(np.abs(g - b).max()) for g, b in zip(got, base))
        rep[f'B{B}'] = {'bytes_identical': same, 'max_abs_diff': mx}
    again = [encode([f])[0] for f in feats[:8]]
    rep['B1_repeat_identical'] = sum(g.tobytes() == b.tobytes() for g, b in zip(again, base[:8]))
    rep['stats'] = eng.stats()
    Path(a.out).write_text(json.dumps(rep, indent=1))
    print(json.dumps(rep))


if __name__ == '__main__':
    main()
