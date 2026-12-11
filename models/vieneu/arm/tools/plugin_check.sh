#!/usr/bin/env bash
# vieneu-v3-turbo arm64 plugin check: builds the arm64 backend for aarch64 Linux
# and runs it under qemu-aarch64 through multimodal.h. PASS = prompt assembly bit-identical to the vendor numpy prompts,
# and one fixture's LM codes hash equal to the recorded value (same codes as the x86 engine and the phones).
#   SRC=<repo> PACK=<arm64 pack dir> FIXTURES=<prep_assets.py dir> ORT_A64=... SEAG2P_A64=... bash plugin_check.sh
# Expected: {"kind":"vn_prompt_test",...,"prompts_bit_identical":12,...,"mismatches":0}; codes_fnv 1b7acada46dc5d78
# for fixture 00 (board load-vi text 0, Hai Dang, temperature 0.8, seed crc32(chunk)<<8).
set -euo pipefail
SRC=${SRC:-work/vp/src}; PACK=${PACK:-work/vp/pack}; FIXTURES=${FIXTURES:-work/vp/phone/fixtures}; OUT=${OUT:-work/vp/build}
M=$SRC/models/vieneu/arm
bash $M/tools/build_plugin.sh a64 >/dev/null
aarch64-linux-gnu-g++ -O2 -std=c++20 -ffp-contract=off -I$SRC/core/include -o $OUT/a64/vn-prompt-test $M/tools/vn_prompt_test.cc \
  $M/vn_prompt.cc $SRC/core/src/registry/json_lite.cc
export QEMU_LD_PREFIX=/usr/aarch64-linux-gnu
qemu-aarch64 -cpu max $OUT/a64/vn-prompt-test --pack $PACK --fixtures $FIXTURES
cd $OUT/a64 && ln -sf libmultimodal.so libmultimodal.so.1
LD_LIBRARY_PATH=$OUT/a64:${ORT_A64:-work/vp/ort/onnxruntime-linux-aarch64-1.24.4}/lib qemu-aarch64 -cpu max ./vieneu-bench \
  --pack $PACK --fixtures $FIXTURES --lanes $PACK/lanes.json --label check --n 1 --warmup 0 \
  --options '{"lm_cpus":"0-3","dec_threads":2,"codec_cpus":"4-5","codec_threads":2}' | grep '"kind":"request"' \
  | grep -q '"codes_fnv":"1b7acada46dc5d78"' && echo "PLUGIN CHECK PASS" || { echo "PLUGIN CHECK FAIL"; exit 1; }
