#!/usr/bin/env bash
# Sano HIP golden test (PLUGIN READY check): renders the first 16 fixtures of tests/fixtures/speech/load-en.jsonl through
# the engine (sano_cli: front end + host stages + GPU kernels, c16 batched) and through the C ABI (multimodal-cli,
# mm_model_load of plugin "sano"), and compares every PCM SHA-256 with models/sano/hip/golden/load-en-16.sha256
# (measured on gfx1100; byte-identical to the earlier engine, within 1 LSB of audio.cpp and of the numpy
# reference). Usage: golden_check.sh BUILD_DIR PACK_DIR [SRC_ROOT]
set -euo pipefail
b=${1:?build dir}; p=${2:?pack dir}; src=${3:-$(cd "$(dirname "$0")/../../../.." && pwd)}
export HSA_ENABLE_DXG_DETECTION=${HSA_ENABLE_DXG_DETECTION:-1}
out=$(mktemp -d "${TMPDIR:-/var/tmp}/sano-golden.XXXXXX")
"$b/bin/sano_cli" --gguf "$p/amy-f32.gguf" --config "$p/config.json" --espeak-library "$p/libespeak-ng.so" \
  --espeak-data "$p/espeak-ng-data" --fixtures "$src/tests/fixtures/speech/load-en.jsonl" --n 16 --concurrency 16 \
  --out "$out/cli" > "$out/cli.json" 2> "$out/cli.err"
( cd "$out/cli" && sha256sum *.s16le | sort -k2 ) > "$out/cli.sha256"
if diff -q "$out/cli.sha256" "$src/models/sano/hip/golden/load-en-16.sha256" >/dev/null; then
  echo "GOLDEN PASS 16/16 (engine, c16)"
else
  diff "$out/cli.sha256" "$src/models/sano/hip/golden/load-en-16.sha256" | head; echo "GOLDEN FAIL"; exit 1
fi
# the same model through the public C ABI (mm_engine_create -> mm_model_load "sano" -> mm_tts_submit), 2 fixtures
for i in 0 7; do
  python3 -c "import json,sys;r=[json.loads(l) for l in open(sys.argv[1]) if l.strip()][int(sys.argv[2])];open(sys.argv[3],'w').write(r['text']);print(r['id'])" \
    "$src/tests/fixtures/speech/load-en.jsonl" $i "$out/t$i.txt" > "$out/id$i"
  "$b/bin/multimodal-cli" --model sano --pack "$p" --device-kind hip --lanes "$src/config/lanes.json" \
    --text-file "$out/t$i.txt" --stream false --format pcm --output "$out/abi$i.pcm" > "$out/abi$i.log" 2>&1
  want=$(grep " $(cat "$out/id$i").s16le" "$src/models/sano/hip/golden/load-en-16.sha256" | cut -d' ' -f1)
  got=$(sha256sum "$out/abi$i.pcm" | cut -d' ' -f1)
  [ "$want" = "$got" ] || { echo "GOLDEN FAIL (C ABI, fixture $i): $got != $want"; cat "$out/abi$i.log"; exit 1; }
done
echo "GOLDEN PASS 2/2 (multimodal.h, multimodal-cli)"
rm -rf "$out"
