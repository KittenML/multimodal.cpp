#!/usr/bin/env bash
# Golden check of the Sano ARM backend through the C ABI only (sano-abi-cli -> libmultimodal -> "sano"/arm-sano):
# the 13 phone fixtures (tests/fixtures-phone13.json), float output, SHA-256 per fixture vs tests/golden-<isa>.sha256.
#   x86-64 (cross-ISA check build: -DMM_SANO_ARM_CHECK=ON) or AArch64 Linux / Android (adb shell).
# Usage: golden_check.sh <build dir> <pack dir from fetch_pack.sh> [avx2|neon]
set -euo pipefail
b=${1:?build dir}; p=${2:?pack dir}; isa=${3:-avx2}
here=$(cd "$(dirname "$0")/.." && pwd)
cli=$(find "$b" -name sano-abi-cli -type f | head -1)
out=$(mktemp -d "${TMPDIR:-$b}/sano-golden.XXXXXX")
"$cli" --lanes "$here/tools/lanes-x86-check.json" --pack "$p" --fixtures "$here/tests/fixtures-phone13.json" \
  --options "{\"threads\":2,\"espeak_library\":\"$p/libespeak-ng.so\",\"espeak_data\":\"$p/espeak-ng-data\"}" \
  --format f32 --out "$out" > "$out/run.jsonl"
(cd "$out" && sha256sum *.f32le | sort -k2) > "$out/got.sha256"
if diff <(sort -k2 "$here/tests/golden-$isa.sha256") "$out/got.sha256" > "$out/diff.txt"; then
  echo "SANO_ARM_GOLDEN PASS $(wc -l < "$out/got.sha256")/13 ($isa)"
else
  echo "SANO_ARM_GOLDEN FAIL ($isa): see $out/diff.txt"; exit 1
fi
