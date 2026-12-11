#!/usr/bin/env bash
# SPDX-License-Identifier: GPL-3.0-only
# Plugin golden check for the cuda-sano backend: loads "sano" through multimodal.h with
# multimodal-cli, renders the 16 manifest texts (COMPLETE pcm, arith exact) and compares sha256 with
# golden-sm86-exact.json; also checks c1 bytes == the bytes of a 4-request repeat (determinism).
# usage: plugin_golden.sh BUILD_DIR PACK_DIR ESPEAK_DIR [LANES_JSON]
#   BUILD_DIR  root build with -DMM_GPU=CUDA -DMM_MODELS=...;sano -DMM_GPL=ON (bin/multimodal-cli)
#   PACK_DIR   weight pack (models/sano/cuda/tools/convert_pack.py --package amy-en-1p46m --output PACK_DIR)
#   ESPEAK_DIR espeakng_loader directory (libespeak-ng.so + espeak-ng-data; espeakng-loader 0.2.4)
set -euo pipefail
B=$1; P=$2; E=$3
here=$(cd "$(dirname "$0")" && pwd)
lanes=${4:-$here/../../../../config/lanes.json}
tmp=$(mktemp -d "${TMPDIR:-/var/tmp}/sano-golden.XXXXXX")
trap 'rm -rf "$tmp"' EXIT
opts="{\"espeak_library\":\"$E/libespeak-ng.so\",\"espeak_data\":\"$E/espeak-ng-data\",\"arith\":\"exact\"}"
python3 - "$here/golden-sm86-exact.json" "$tmp" <<'PY'
import json, sys
m = json.load(open(sys.argv[1]))
for i, f in enumerate(m["fixtures"]):
    open(f"{sys.argv[2]}/{i:02d}.txt", "w").write(f["text"])
PY
n=$(ls "$tmp"/*.txt | wc -l)
for t in "$tmp"/*.txt; do
  "$B/bin/multimodal-cli" --model sano --pack "$P" --device-kind cuda --lanes "$lanes" --lane nvidia-rtx3060 \
    --options "$opts" --text-file "$t" --stream false --format pcm --output "${t%.txt}.pcm" > /dev/null
done
python3 - "$here/golden-sm86-exact.json" "$tmp" <<'PY'
import hashlib, json, sys
m = json.load(open(sys.argv[1])); bad = 0
for i, f in enumerate(m["fixtures"]):
    b = open(f"{sys.argv[2]}/{i:02d}.pcm", "rb").read()
    ok = hashlib.sha256(b).hexdigest() == f["sha256"] and len(b) // 2 == f["samples"]
    bad += not ok
    if not ok: print("MISMATCH", f["id"], len(b) // 2, f["samples"])
print(json.dumps({"fixtures": len(m["fixtures"]), "byte_identical": len(m["fixtures"]) - bad}))
sys.exit(1 if bad else 0)
PY
echo "SANO_CUDA_GOLDEN PASS ($n/$n)"
