#!/usr/bin/env bash
# Golden test of the whisper-turbo HIP backend (vck-hip) through the public C ABI (multimodal.h), on a ROCm host with a
# gfx1100 GPU. Fetches LibriSpeech test-clean (pinned sha256), decodes 16 clips to 16 kHz s16 WAV with ffmpeg (FLAC is
# lossless, so the samples are exact), runs vcw_abi_check at concurrency 1 and 16, and requires every transcript to
# equal golden-board16.json (reference transcripts from the HIP engine).
#   usage: golden_hip.sh BUILD_DIR PACK [WORK_DIR]
#     BUILD_DIR  e.g. build/hip-gfx1100 (needs bin/vcw_hip_abi_check)
#     PACK       the ggml fp16 model file, or a directory holding ggml-model.bin / ggml-large-v3-turbo.bin
# Exit 0 = PASS. Needs: curl, ffmpeg, python3, tar.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
root=$(cd "$here/../../../.." && pwd)
BD=$(cd "$1" && pwd); PACK=$2; W=${3:-$BD/golden-whisper}
if [ -d "$PACK" ]; then
  for f in "$PACK"/ggml-model.bin "$PACK"/ggml-large-v3-turbo.bin; do [ -f "$f" ] && { PACK=$f; break; }; done
fi
[ -f "$PACK" ] || { echo "no model file at $PACK"; exit 2; }
X=$(find "$BD" -name vcw_hip_abi_check -type f | head -1)
[ -x "$X" ] || { echo "vcw_hip_abi_check not built in $BD"; exit 2; }
mkdir -p "$W/wav"
A=$W/test-clean.tar.gz
if [ ! -f "$A" ]; then curl -sSfL -o "$A.part" https://www.openslr.org/resources/12/test-clean.tar.gz && mv "$A.part" "$A"; fi
echo "39fde525e59672dc6d1551919b1478f724438a95aa55f874b576be21967e6c23  $A" | sha256sum -c --quiet
ids=$(python3 -c "import json,sys;print(' '.join(c['id'] for c in json.load(open(sys.argv[1]))['clips']))" "$here/golden-board16.json")
members=""
for i in $ids; do IFS=- read s c u <<< "$i"; members="$members LibriSpeech/test-clean/$s/$c/$i.flac"; done
[ -f "$W/.extracted" ] || { tar -xzf "$A" -C "$W" $members; touch "$W/.extracted"; }
: > "$W/list.txt"
for i in $ids; do
  IFS=- read s c u <<< "$i"
  [ -f "$W/wav/$i.wav" ] || ffmpeg -loglevel error -y -i "$W/LibriSpeech/test-clean/$s/$c/$i.flac" -ac 1 -ar 16000 -c:a pcm_s16le "$W/wav/$i.wav"
  printf '%s\t%s\n' "$i" "$W/wav/$i.wav" >> "$W/list.txt"
done
export HSA_ENABLE_DXG_DETECTION=${HSA_ENABLE_DXG_DETECTION:-1}
rc=0
for c in 1 16; do
  "$X" --lanes "$root/config/lanes.json" --pack "$PACK" --list "$W/list.txt" --concurrency $c --out "$W/out-c$c.jsonl" \
       --options '{"max_active":16}' 2> "$W/out-c$c.err" || rc=1
  python3 - "$here/golden-board16.json" "$W/out-c$c.jsonl" "$c" <<'EOF' || rc=1
import json, sys
gold = {c["id"]: c["text"] for c in json.load(open(sys.argv[1]))["clips"]}
got = {r["id"]: r for r in map(json.loads, open(sys.argv[2]))}
bad = [i for i in gold if i not in got or got[i]["status"] != 0 or got[i]["text"] != gold[i]]
print(f"golden whisper-turbo vck-hip c{sys.argv[3]}: {len(gold) - len(bad)}/{len(gold)} identical")
for i in bad: print("  MISMATCH", i, repr(got.get(i, {}).get("text")), "!=", repr(gold[i]))
sys.exit(1 if bad else 0)
EOF
done
[ $rc = 0 ] && echo "GOLDEN PASS" || echo "GOLDEN FAIL"
exit $rc
