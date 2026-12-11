#!/usr/bin/env bash
# mithi-hip plugin check (lane golden test, core/INTEGRATION.md section 3.5). On an RX 7900 XTX host:
#   bash models/mithi/hip/tests/plugin_check.sh <build_dir> <pack_dir> <assets_dir> <fe_python> [out_dir]
# 1. the plugin loads through multimodal.h (multimodal-cli, mm_model_load) and serves one seeded request;
# 2. batch invariance + determinism: 8 quality-en-v1 fixtures (seed 0) through mithi_cli with 64 writer slots and a
#    16-piece tail batch vs ONE slot and a 1-piece tail batch, in two fresh processes: PCM16 bytes identical;
# 3. golden: those PCM16 hashes equal models/mithi/hip/tests/golden-gfx1100.json (ROCm 7.2.4, gfx1100).
set -euo pipefail
B=${1:?build dir}; P=${2:?pack}; A=${3:?assets}; PY=${4:?front-end python}; O=${5:-/tmp/mithi_plugin_check}
H=$(cd "$(dirname "$0")/.." && pwd); R=$(cd "$H/../../.." && pwd)   # H = models/mithi/hip, R = repo root
mkdir -p "$O"
export HSA_ENABLE_DXG_DETECTION=1
FE="$PY $R/models/mithi/frontend/mithi_fe_helper.py --assets $A"
OPTS="{\"assets\":\"$A\",\"helper_python\":\"$PY\",\"helper_script\":\"$R/models/mithi/frontend/mithi_fe_helper.py\",\"helpers\":1,\"warmup\":1,\"tail_arena_mb\":2048}"
"$B/bin/multimodal-cli" --model mithi --pack "$P" --device-kind hip --lane amd-rx7900xtx --lanes "$R/config/lanes.json" \
  --options "$OPTS" --text "Hello from Voice dot cpp." --voice charvi --seed 7 --stream false --format pcm --output "$O/cli.pcm"
test -s "$O/cli.pcm"
for run in big1 big2 one; do
  if [ $run = one ]; then X="--rows 1 --tail-batch 1"; else X="--rows 64 --tail-batch 16"; fi
  "$B/bin/mithi_hip_cli" synth --pack "$P" --fe "$FE" --fe-instances 1 --texts "$R/tests/fixtures/speech/quality-en-v1.jsonl" --n 8 --seed 0 \
    $X --arena-mb 2048 --out "$O/$run" > "$O/$run.log"
done
python3 - "$O" "$H/tests/golden-gfx1100.json" <<'PY'
import hashlib, json, sys, struct
from pathlib import Path
o, gold = Path(sys.argv[1]), Path(sys.argv[2])
def h(p):
    import array
    a = array.array('f'); a.frombytes(p.read_bytes())
    pcm = bytearray()
    for x in a:
        v = int(round(x * 32768.0)) if abs(x * 32768.0 - round(x * 32768.0)) != 0.5 else int(2 * round(x * 32768.0 / 2))
        v = max(-32768, min(32767, v)); pcm += struct.pack('<h', v)
    return hashlib.sha256(pcm).hexdigest()
res = {r: [h(o / r / f'{i:04}.f32') for i in range(8)] for r in ('big1', 'big2', 'one')}
ok_det = res['big1'] == res['big2']
ok_inv = res['big1'] == res['one']
g = json.loads(gold.read_text())['pcm16_sha256'] if gold.exists() else None
ok_gold = g == res['big1'] if g else None
print(json.dumps(dict(determinism=ok_det, batch_invariance=ok_inv, golden=ok_gold, hashes=res['big1']), indent=1))
sys.exit(0 if ok_det and ok_inv and ok_gold is not False else 1)
PY
