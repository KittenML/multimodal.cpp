"""Ablation attribution of the HIP engine (rocprof unavailable on WSL2): per-call time with classes of work removed.
Usage: python ablate.py PACK FIXTURES N BATCH GEMM_MODE OUT_JSON"""
import ctypes, json, statistics, sys, time
from pathlib import Path
import numpy as np, soundfile as sf
sys.path.insert(0, str(Path(__file__).resolve().parent))
from indic_hip import IndicHip
pack, fx, n, B, gm, out = sys.argv[1], Path(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4]), int(sys.argv[5]), sys.argv[6]
rows = [json.loads(l) for l in (fx / 'fixtures.jsonl').read_text().splitlines()][:n]
x = [sf.read(str(fx / r['audio_path']), dtype='int16')[0].astype(np.float32) / 32768 for r in rows]
e = IndicHip(pack, 'hi', n3max=4096, bmax=max(B, 1), tmax=2048)
e.set_gemm(gm)
e.lib.vci_set_skip.argtypes = [ctypes.c_void_p, ctypes.c_int]
groups = [x[i:i + B] for i in range(0, len(x), B)]
res = {}
for name, mask in [('full', 0), ('no_attention', 1), ('no_dwconv', 2), ('no_res_ln', 4), ('no_gemm', 8), ('no_swish_glu', 16), ('only_frontend_sub_head', 31)]:
    e.lib.vci_set_skip(e.h, mask)
    for g in groups: e.run(g)
    ts = []
    for rep in range(3):
        for g in groups:
            s = time.perf_counter(); e.run(g); ts.append((time.perf_counter() - s) * 1000)
    res[name] = statistics.median(ts)
full = res['full']
res['attributed_ms'] = {k[3:] if k.startswith('no_') else k: round(full - v, 2) for k, v in res.items() if k.startswith('no_')}
res['attributed_ms']['frontend_sub_head_sync'] = round(res['only_frontend_sub_head'], 2)
print(json.dumps({'batch': B, 'gemm_mode': gm, 'full_ms': round(full, 2), 'attributed_ms': res['attributed_ms']}))
Path(out).write_text(json.dumps(res, indent=1))
