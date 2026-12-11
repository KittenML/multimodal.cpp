"""Check batch invariance of the rocBLAS GEMM modes.

Modes: default (rocBLAS heuristic), table (per-exact-M tuned, fixed table), pinned (one solution per
(N, K) for every M; atomics off), invariant (own sgemm_nt). For each mode:
  - bits: every clip alone (B = 1) vs inside packed batches of 16 and 64 (other clips around it): encoder output rows
    (XN, after norm_out of layer 24) and CTC logits (LG) compared bit for bit, plus frame ids;
  - repeat: the same batch twice in one process (determinism);
  - S1 timing: c1 = per-clip B=1 forward (median of per-clip medians over `reps`), b16 = packed batches of 16 (req/s).
Usage:
  python invariance.py tune  --pack P --out TABLE.tsv --report R.json [--n3max 4096]
  python invariance.py check --pack P --fixtures DIR --ref REF.json --modes default,table,pinned --table T.tsv
         --pinned PIN.tsv --out OUT.json [--n 64] [--reps 3]
"""
import argparse
import ctypes
import json
import statistics
import sys
import time
from pathlib import Path

import numpy as np
import soundfile as sf

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from indic_hip import IndicHip, ctc_text  # noqa: E402


def api(lib):
    lib.vci_blas_pin_tune.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_char_p, ctypes.c_int]
    lib.vci_blas_pin_save.argtypes = [ctypes.c_void_p, ctypes.c_char_p]
    lib.vci_set_blas_table.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_int]
    lib.vci_set_blas_pinned.argtypes = [ctypes.c_void_p, ctypes.c_int]
    lib.vci_blas_pin_misses.restype = ctypes.c_long
    lib.vci_blas_pin_misses.argtypes = [ctypes.c_void_p]


def engine(a, mode):
    e = IndicHip(a.pack, 'hi', n3max=a.n3max, bmax=64, tmax=2048)
    api(e.lib)
    e.set_attn(True)
    if mode == 'table':
        if e.lib.vci_set_blas_table(e.h, a.table.encode(), 1) < 0:
            raise RuntimeError(e.lib.vci_error().decode())
    elif mode == 'pinned':
        if e.lib.vci_set_blas_table(e.h, a.pinned.encode(), 1) < 0 or e.lib.vci_set_blas_pinned(e.h, 1) < 0:
            raise RuntimeError(e.lib.vci_error().decode())
    elif mode == 'invariant':
        e.set_gemm(1)
    return e


def frames(n):
    nf = n // 160 + 1
    t1 = (nf - 1) // 2 + 1
    t2 = (t1 - 1) // 2 + 1
    return (t2 - 1) // 2 + 1


def fwd(e, pcms):
    ids = e.run(pcms)
    n3 = sum(len(x) for x in ids)
    xn = e.buffer('XN', n3 * 1024).view(np.uint32).reshape(n3, 1024)
    lg = e.buffer('LG', n3 * 257).view(np.uint32).reshape(n3, 257)
    rows, o = [], 0
    for x in ids:
        rows.append((x, xn[o:o + len(x)].copy(), lg[o:o + len(x)].copy()))
        o += len(x)
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('cmd', choices=['tune', 'check', 'diag', 'fulltable'])
    ap.add_argument('--pack', required=True)
    ap.add_argument('--fixtures', type=Path)
    ap.add_argument('--ref', type=Path)
    ap.add_argument('--modes', default='default,table,pinned')
    ap.add_argument('--table')
    ap.add_argument('--pinned')
    ap.add_argument('--out', required=True)
    ap.add_argument('--report')
    ap.add_argument('--n', type=int, default=64)
    ap.add_argument('--reps', type=int, default=3)
    ap.add_argument('--n3max', type=int, default=4096)
    ap.add_argument('--tune-reps', type=int, default=3)
    a = ap.parse_args()

    if a.cmd == 'fulltable':   # offline per-exact-M rocBLAS table for every single-request encoder length 1..512
        e = IndicHip(a.pack, 'hi', n3max=a.n3max, bmax=64, tmax=2048)
        api(e.lib)
        e.set_attn(True)
        if a.table:
            e.lib.vci_set_blas_table(e.h, a.table.encode(), 1)   # start from an existing table (rows kept)
        if e.lib.vci_set_blas_table(e.h, a.out.encode(), 0) < 0:   # lazy: tune unseen M <= 512 and append to OUT
            raise RuntimeError(e.lib.vci_error().decode())
        rng = np.random.default_rng(0)
        t0, done = time.time(), set()
        for n in range(512 * 1280, 0, -160):   # every encoder length 1..512 (t3 = f(n) is monotone in n)
            t3 = frames(n)
            if t3 < 1 or t3 in done:
                continue
            done.add(t3)
            e.run([(rng.standard_normal(n) * 0.05).astype(np.float32)])
        rows = sum(1 for _ in open(a.out))
        print(json.dumps({'lengths': len(done), 'table_rows': rows, 'seconds': time.time() - t0}))
        return
    if a.cmd == 'tune':
        e = IndicHip(a.pack, 'hi', n3max=a.n3max, bmax=64, tmax=2048)
        api(e.lib)
        e.set_attn(True)
        buf = ctypes.create_string_buffer(1 << 22)
        t0 = time.time()
        if e.lib.vci_blas_pin_tune(e.h, a.tune_reps, buf, 1 << 22) < 0:
            raise RuntimeError(e.lib.vci_error().decode())
        rep = json.loads(buf.value.decode())
        rep['seconds'] = time.time() - t0
        n = e.lib.vci_blas_pin_save(e.h, a.out.encode())
        rep['pinned_shapes'] = n
        Path(a.report).write_text(json.dumps(rep, indent=1))
        print(json.dumps({'pinned_shapes': n, 'seconds': rep['seconds'],
                          'shapes': [(s['N'], s['K'], s['candidates'], s.get('invariant'), s['solution'], round(s['score'], 3), round(s['default_score'], 3)) for s in rep['shapes']]}))
        return

    rows = [json.loads(l) for l in (a.fixtures / 'fixtures.jsonl').read_text().splitlines()][:a.n]
    if a.cmd == 'diag':   # needs VCI_NO_ALIAS=1: per-stage bits of each clip alone vs inside one batch of 16
        import os
        assert os.environ.get('VCI_NO_ALIAS') == '1'
        pcms = [sf.read(str(a.fixtures / r['audio_path']), dtype='int16')[0].astype(np.float32) / 32768 for r in rows[:16]]
        out = {}
        for mode in a.modes.split(','):
            e = engine(a, mode)

            def stages(batch):
                ids = e.run(batch)
                nfs = [len(x) // 160 + 1 for x in batch]
                t3 = [len(x) for x in ids]
                bufs = {'X0': (e.buffer('X0', sum(nfs) * 80), nfs, 80), 'Y': (e.buffer('Y', sum(t3) * 1024), t3, 1024),
                        'XN': (e.buffer('XN', sum(t3) * 1024), t3, 1024)}
                res = []
                for k in range(len(batch)):
                    d = {}
                    for name, (buf, ns, w) in bufs.items():
                        o = sum(ns[:k])
                        d[name] = buf[o * w:(o + ns[k]) * w].view(np.uint32).copy()
                    res.append(d)
                return res
            alone = [stages([p])[0] for p in pcms]
            grp = list(range(1, 16)) + [0]
            inb = stages([pcms[i] for i in grp])
            cnt = {k: 0 for k in ('X0', 'Y', 'XN')}
            first_bad = {}
            for j, i in enumerate(grp):
                for k in cnt:
                    same = np.array_equal(alone[i][k], inb[j][k])
                    cnt[k] += same
                    if not same and k not in first_bad:
                        diff = np.nonzero(alone[i][k] != inb[j][k])[0]
                        first_bad[k] = {'clip': i, 'n_diff_words': int(len(diff)), 'first_word': int(diff[0])}
            out[mode] = {'identical_of_16': cnt, 'first_diff': first_bad}
            print(mode, json.dumps(out[mode]), flush=True)
            e.lib.vci_destroy(e.h)
        Path(a.out).write_text(json.dumps(out, indent=1))
        return
    pcms = [sf.read(str(a.fixtures / r['audio_path']), dtype='int16')[0].astype(np.float32) / 32768 for r in rows]
    ids = [r['id'] for r in rows]
    ref = json.loads(a.ref.read_text())['items'] if a.ref else {}
    vocab = json.loads((Path('work/vc/assets/indic/assets/vocab.json')).read_text())['hi']
    out = {'n': len(rows), 'modes': {}}
    for mode in a.modes.split(','):
        e = engine(a, mode)
        res = {}
        # bits: alone vs in batches of 16 and 64 (rotated so each clip sits at different positions)
        alone = [fwd(e, [p])[0] for p in pcms]
        for bs in (16, 'fill'):
            same_ids = same_xn = same_lg = 0
            groups, cur, fr = [], [], 0
            for i in range(len(pcms)):   # bs = 'fill': greedy packing up to n3max encoder frames (the server's batches)
                f = frames(len(pcms[i]))
                if cur and ((bs == 'fill' and fr + f > a.n3max) or (bs != 'fill' and len(cur) == bs)):
                    groups.append(cur); cur, fr = [], 0
                cur.append(i); fr += f
            groups.append(cur)
            for grp in groups:
                grp = grp[1:] + grp[:1]   # rotate: the first clip is last in its batch
                got = fwd(e, [pcms[i] for i in grp])
                for i, (x, xn, lg) in zip(grp, got):
                    same_ids += np.array_equal(x, alone[i][0])
                    same_xn += np.array_equal(xn, alone[i][1])
                    same_lg += np.array_equal(lg, alone[i][2])
            res[f'b{bs}_vs_b1'] = {'ids': same_ids, 'xn_bits': same_xn, 'lg_bits': same_lg, 'n': len(pcms), 'batches': len(groups),
                                   'max_batch': max(len(g) for g in groups)}
        r1 = fwd(e, pcms[:16]); r2 = fwd(e, pcms[:16])
        res['repeat_b16_bits'] = sum(np.array_equal(x[1], y[1]) for x, y in zip(r1, r2))
        res['text_eq_ref_b1'] = sum(ctc_text(alone[i][0], vocab) == ref[ids[i]]['text'] for i in range(len(ids)) if ids[i] in ref)
        # S1 timing
        per = []
        for i, p in enumerate(pcms[:32]):
            ts = []
            for _ in range(a.reps):
                t = time.perf_counter(); e.run([p]); ts.append((time.perf_counter() - t) * 1000)
            per.append(statistics.median(ts))
        res['c1_ms_median'] = statistics.median(per)
        t = time.perf_counter(); nreq = 0
        for _ in range(a.reps):
            for start in range(0, len(pcms) - 15, 16):
                e.run(pcms[start:start + 16]); nreq += 16
        res['b16_rps'] = nreq / (time.perf_counter() - t)
        if mode == 'pinned':
            res['pin_misses'] = int(e.lib.vci_blas_pin_misses(e.h))
        res['vram_bytes'] = e.vram_bytes()
        out['modes'][mode] = res
        print(mode, json.dumps(res), flush=True)
        e.lib.vci_destroy(e.h)
    Path(a.out).write_text(json.dumps(out, indent=1))


if __name__ == '__main__':
    main()
