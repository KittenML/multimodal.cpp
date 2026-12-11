#!/usr/bin/env bash
# indic-conformer vck-hip plugin check. Needs a gfx1100 GPU.
#   bash models/indic/hip/tests/plugin_check.sh <build dir> <pack.vcpk> <fixtures dir> <reference.json> [blas table]
# 1. multimodal-cli loads the plugin (mm_model_load through multimodal.h) and prints its info;
# 2. vc-indic-transcribe transcribes every fixture at c1 and c16 through the C ABI (CTC, language from the fixture or
#    hi); every transcript must equal the vendor ORT CPU FP32 reference (items[id].text). Exit 0 iff all identical.
set -uo pipefail
B=$1; PK=$2; FX=$3; REF=$4; TAB=${5:-}
SRC=$(cd "$(dirname "$0")/../../../.." && pwd)
CLI=$(find "$B" -name multimodal-cli -type f | head -1); TX=$(find "$B" -name vc-indic-transcribe -type f | head -1)
L="--lanes $SRC/config/lanes.json --lane amd-rx7900xtx"
OPT='{"blas_mode":"default"}'; [ -n "$TAB" ] && OPT="{\"blas_mode\":\"table\",\"blas_table\":\"$TAB\"}"
export HSA_ENABLE_DXG_DETECTION=${HSA_ENABLE_DXG_DETECTION:-1}
"$CLI" --model indic-conformer --pack "$PK" --device-kind hip $L --info > /tmp/indic_cli_info.$$ 2>&1 || { cat /tmp/indic_cli_info.$$; echo "FAIL: multimodal-cli could not load indic-conformer"; exit 1; }
grep -q "vck-hip" /tmp/indic_cli_info.$$ && echo "PASS multimodal-cli load (vck-hip)" || { cat /tmp/indic_cli_info.$$; echo "FAIL: backend is not vck-hip"; exit 1; }
rm -f /tmp/indic_cli_info.$$
rc=0
for c in 1 16; do
  out=$(mktemp); "$TX" --pack "$PK" --fixtures "$FX" $L --options "$OPT" --concurrency $c --out "$out" 2>/dev/null || { echo "FAIL: transcribe c$c"; exit 1; }
  python3 - "$out" "$REF" "$c" <<'PY' || rc=1
import json, sys
o, ref, c = json.load(open(sys.argv[1]))['items'], json.load(open(sys.argv[2]))['items'], sys.argv[3]
n = sum(1 for k in o if k in ref); same = sum(1 for k, v in o.items() if k in ref and v['text'] == ref[k]['text'])
print(('PASS' if same == n and n > 0 else 'FAIL') + f' c{c}: {same}/{n} transcripts identical to the reference')
sys.exit(0 if same == n and n > 0 else 1)
PY
  rm -f "$out"
done
exit $rc
