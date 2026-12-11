#!/usr/bin/env bash
# models/sano/cpu/tests/golden_check.sh BUILD_DIR PACK_DIR ESPEAK_PKG_DIR [REPO_ROOT]
# The sano cpu-sano golden test: synthesizes the 40 board quality fixtures + the first 64 open-en load fixtures
# through multimodal.h (multimodal-cli, complete PCM) and compares each PCM's sha256 with golden.json (bytes of the
# Sano CPU at 481514a; x86-64 AVX2). Exit 0 = 104/104 identical.
#   PACK_DIR: amy-f32.gguf + config.json (ampixa/sanoTTS @ 4a8194aa gguf/amy/)
#   ESPEAK_PKG_DIR: the espeakng_loader 0.2.4 package dir (libespeak-ng.so + espeak-ng-data)
set -euo pipefail
B=$1; P=$2; E=$3; R=${4:-$(cd "$(dirname "$0")/../../../.." && pwd)}
H=$(cd "$(dirname "$0")" && pwd)
W=$(mktemp -d -p "${TMPDIR:-/var/tmp}" sano-golden.XXXXXX)
OPTS="{\"espeak_library\":\"$E/libespeak-ng.so\",\"espeak_data\":\"$E/espeak-ng-data\",\"threads\":4,\"warmup\":false}"
python3 - "$R" "$W" <<'PY'
import json, sys
r, w = sys.argv[1], sys.argv[2]
q = [json.loads(l) for l in open(f'{r}/tests/fixtures/speech/quality-en-v1.jsonl') if l.strip()]
o = [json.loads(l) for l in open(f'{r}/tests/fixtures/speech/open-en.jsonl') if l.strip()][:64]
for f in q + o:
    open(f"{w}/{f['id']}.txt", 'w').write(f['text'])
PY
fail=0; n=0
for t in "$W"/*.txt; do
  id=$(basename "$t" .txt)
  "$B/bin/multimodal-cli" --model sano --pack "$P" --device-kind cpu --lanes "$R/config/lanes.json" --lane cpu-zen2-6c \
    --options "$OPTS" --text-file "$t" --stream false --format pcm --output "$W/$id.pcm" > /dev/null 2>&1 || { echo "FAIL $id (cli)"; fail=$((fail+1)); continue; }
  got=$(sha256sum "$W/$id.pcm" | cut -d' ' -f1)
  want=$(python3 -c "import json,sys; print(json.load(open('$H/golden.json'))['sha256'][sys.argv[1]])" "$id")
  n=$((n+1))
  [ "$got" = "$want" ] || { echo "FAIL $id $got != $want"; fail=$((fail+1)); }
done
rm -rf "$W"
echo "sano cpu golden: $((n-fail))/$n identical"
[ $fail -eq 0 ]
