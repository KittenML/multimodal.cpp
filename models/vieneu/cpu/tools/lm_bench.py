#!/usr/bin/env python3
"""Synthetic LM timing (idle engine): backbone step / acoustic tick / prefill vs batch rows; phase breakdown."""
import ctypes, json, os, sys
os.environ.setdefault('VCVN_PROFILE', '1')
lib = ctypes.CDLL(sys.argv[1]); pack = sys.argv[2].encode()
cpus = [int(x) for x in sys.argv[3].split(',')]
lib.vcvn_create.restype = ctypes.c_void_p
lib.vcvn_create.argtypes = [ctypes.c_char_p, ctypes.POINTER(ctypes.c_int), ctypes.c_int, ctypes.c_int, ctypes.c_int]
lib.vcvn_bench.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.POINTER(ctypes.c_double)]
lib.vcvn_phase_stats.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_double)]
e = lib.vcvn_create(pack, (ctypes.c_int * len(cpus))(*cpus), len(cpus), 8, 1024)
names = {0: 'bb.ln1', 1: 'bb.qkv', 2: 'bb.rope', 3: 'bb.attn', 4: 'bb.o', 5: 'bb.ln2', 6: 'bb.gu', 7: 'bb.down',
         10: 'ac.norm1q', 11: 'ac.qkv', 12: 'ac.attn', 13: 'ac.quanto', 14: 'ac.o', 15: 'ac.ln2q', 16: 'ac.gu',
         17: 'ac.quanth', 18: 'ac.down', 19: 'heads', 20: 'text_heads', 21: 'sample'}
res = {}
for B in [int(x) for x in sys.argv[4].split(',')]:
    before = (ctypes.c_double * 64)(); lib.vcvn_phase_stats(e, before)
    o = (ctypes.c_double * 3)()
    lib.vcvn_bench(e, B, 250, 20, o)
    after = (ctypes.c_double * 64)(); lib.vcvn_phase_stats(e, after)
    ph = {names[i]: round((after[i] - before[i]) * 1000, 2) for i in names if after[32 + i] > before[32 + i]}
    res[f'B{B}'] = {'backbone_step_ms': o[0], 'acoustic_tick_ms': o[1], 'prefill_T250_ms': o[2], 'phase_ms_total': ph}
print(json.dumps(res, indent=1))
