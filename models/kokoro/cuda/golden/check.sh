#!/usr/bin/env bash
# Golden check of the kokoro vck-cuda plugin through multimodal.h (PLUGIN READY test).
#   check.sh <build dir> <pack dir> <g2p python> <g2p helper.py>
# Runs kokoro_abi_check on the 16 golden texts (seed 0): repeat c1 must be 16/16 equal, c4/c16 bytes must equal c1
# (batch invariance), and on an RTX 3060 (sm_86) every PCM must match golden/rtx3060-sm86.sha256. Other GPUs: the
# hash comparison is reported but not enforced (cuBLAS may pick other kernels for the per-request noise conv).
set -euo pipefail
B=$1; P=$2; PY=$3; H=$4
here=$(cd "$(dirname "$0")" && pwd)
root=$(cd "$here/../../../.." && pwd)
out=$(mktemp -d)
NVIDIA_TF32_OVERRIDE=0 "$B/bin/kokoro_abi_check" --pack "$P" --lanes "$root/config/lanes.json" --texts "$here/texts16.jsonl" \
  --n 16 --levels 4,16 --seed 0 --out "$out" --options "{\"g2p_cmd\":[\"$PY\",\"$H\"],\"g2p_instances\":2}" > "$out/log.jsonl"
grep -q '"repeat_c1","n":16,"ok":16,"bytes_equal":16' "$out/log.jsonl" || { echo "FAIL repeat"; exit 1; }
[ "$(grep -c '"bytes_equal_to_c1":16' "$out/log.jsonl")" = 2 ] || { echo "FAIL batch invariance"; exit 1; }
(cd "$out" && for i in $(seq 0 15); do sha256sum "$i.pcm"; done) > "$out/got.sha256"
gpu=$(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)
if diff -q <(awk '{print $1}' "$out/got.sha256") <(awk '{print $1}' "$here/rtx3060-sm86.sha256") > /dev/null; then
  echo "PASS: repeat 16/16, batch-invariant, golden hashes 16/16 ($gpu)"
elif [[ "$gpu" == *"RTX 3060"* ]]; then
  echo "FAIL golden hashes on $gpu"; diff <(awk '{print $1}' "$out/got.sha256") <(awk '{print $1}' "$here/rtx3060-sm86.sha256") | head; exit 1
else
  echo "PASS (repeat + batch invariance); golden hashes differ on $gpu (not enforced off RTX 3060)"
fi
