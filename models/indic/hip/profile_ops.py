"""Per-op GPU time attribution of the Multimodal.cpp HIP engine (hipEvent pairs; rocprofv3 crashes on WSL2).
Usage: python profile_ops.py PACK FIXTURES N BATCH OUT_JSON"""
import json, sys
from pathlib import Path
import numpy as np, soundfile as sf
sys.path.insert(0, str(Path(__file__).resolve().parent))
from indic_hip import IndicHip, set_profile, profile_dump
pack, fx, n, B, out = sys.argv[1], Path(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4]), sys.argv[5]
rows = [json.loads(l) for l in (fx / 'fixtures.jsonl').read_text().splitlines()][:n]
x = [sf.read(str(fx / r['audio_path']), dtype='int16')[0].astype(np.float32) / 32768 for r in rows]
e = IndicHip(pack, 'hi', n3max=4096, bmax=max(B, 1), tmax=2048)
groups = [x[i:i + B] for i in range(0, len(x), B)]
for g in groups: e.run(g)
set_profile(e, True)
for g in groups: e.run(g)
prof = profile_dump(e)
tot = sum(v['ms'] for v in prof.values())
frames = sum(len(r) // 160 + 1 for r in x)
res = {'n': n, 'batch': B, 'calls': len(groups), 'total_gpu_ms': tot, 'per_call_ms': tot / len(groups),
       'ops': dict(sorted(((k, {**v, 'share': v['ms'] / tot, 'ms_per_call': v['ms'] / len(groups)}) for k, v in prof.items()), key=lambda kv: -kv[1]['ms']))}
Path(out).write_text(json.dumps(res, indent=1))
print(json.dumps({'per_call_ms': res['per_call_ms'], 'top': [(k, round(v['ms_per_call'], 3), round(v['share'], 3)) for k, v in list(res['ops'].items())[:14]]}))
