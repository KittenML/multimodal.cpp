#!/usr/bin/env bash
# Mithi CUDA backend golden check (PLUGIN READY test). Needs a CUDA build with -DMM_MODELS="stub;mithi" (+ server),
# the pack and reference goldens from tools/convert_pack.py, the publisher assets and a front-end python env.
#   golden_check.sh BUILD_DIR PACK(mithi.vcmp) GOLDEN_DIR ASSETS_DIR FE_PYTHON
# PASS requires complete manifest coverage, decoder SNR >= 60 dB for each teacher-forced piece,
# at most one writer-code mismatch (23/24 on the standard manifest), and all PCM lengths equal to the reference.
set -euo pipefail
B=$1; PACK=$2; G=$3; A=$4; PY=$5
HERE=$(cd "$(dirname "$0")" && pwd)
OUT=$(mktemp -d "${TMPDIR:-/var/tmp}/mithi-golden.XXXXXX")
"$B/bin/mithi_cuda_cli" teacher --pack "$PACK" --golden "$G" > "$OUT/teacher.jsonl"
"$B/bin/mithi_cuda_cli" run --pack "$PACK" --assets "$A" --helper-script "$HERE/../../frontend/mithi_fe_helper.py" \
  --helper-python "$PY" --fixtures "$G/fixtures.jsonl" --conc 4 --out "$OUT" > "$OUT/run.json"
"$PY" -I "$HERE/parity.py" --golden "$G" --run "$OUT" --json "$OUT/parity.json" > "$OUT/parity.txt"
rc=0
res=$("$PY" -I "$HERE/golden_gate.py" "$G" "$OUT") || rc=$?
echo "$res (evidence $OUT)"
exit "$rc"
