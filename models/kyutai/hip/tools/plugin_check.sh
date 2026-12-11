#!/usr/bin/env bash
# kyutai-tts (vck-hip) plugin check for an RX 7900 XTX with ROCm.
#   1. engine library + CLI build (hipcc, gfx1100), 2. batch invariance: 24 seeded requests at c1, c16 and c64 must
#   give byte-identical WAVs, 3. multimodal-server (built with MM_MODELS containing kyutai) loads kyutai-tts through
#   multimodal.h and serves /v1/audio/speech (pcm stream + wav) and /metrics, rejects an unsupported sampler (400).
# usage: plugin_check.sh <repo root> <build dir with bin/multimodal-server> <pack dir> <fixtures.jsonl> <work dir>
set -euo pipefail
ROOT=$1; BUILD=$2; PACK=$3; FX=$4; W=$5
export HSA_ENABLE_DXG_DETECTION=1
mkdir -p "$W"
bash "$ROOT/models/kyutai/hip/tools/build_standalone.sh" "$ROOT/models/kyutai/hip" "$W/kb" | tail -1
for c in 1 16 64; do
  mkdir -p "$W/inv-c$c"
  "$W/kb/kyh_cli" --pack "$PACK" --fixtures "$FX" --n 24 --conc $c --rows 64 --seed-base 11 --wav-dir "$W/inv-c$c" > /dev/null
done
d=0; for f in "$W"/inv-c1/*.wav; do b=$(basename "$f"); cmp -s "$f" "$W/inv-c16/$b" || d=$((d+1)); cmp -s "$f" "$W/inv-c64/$b" || d=$((d+1)); done
echo "batch invariance: 24 x (c16, c64) vs c1 -> $d differing files"; [ $d -eq 0 ]
cat > "$W/server.json" <<JSON
{"engines": {"gpu0": {"device_kind": "hip", "device": 0, "lane": "amd-rx7900xtx", "lanes_json": "$ROOT/config/lanes.json"}},
 "models": [{"name": "kyutai-tts", "backend": "multimodal", "engine": "gpu0", "plugin": "kyutai-tts", "pack": "$PACK",
             "options": {"max_rows": 64}, "max_inflight": 64, "max_queue": 1024}]}
JSON
"$BUILD/bin/multimodal-server" --config "$W/server.json" --port 8195 --allow-no-auth > "$W/server.log" 2>&1 &
P=$!
for i in $(seq 1 240); do curl -sf http://127.0.0.1:8195/health > /dev/null && break; sleep 0.25; done
H='Content-Type: application/json'
c1=$(curl -s -o "$W/a.pcm" -w "%{http_code}" -H "$H" -d '{"model":"kyutai-tts","input":"Plugin check, one two three.","response_format":"pcm","stream":true,"seed":5}' http://127.0.0.1:8195/v1/audio/speech)
c2=$(curl -s -o "$W/b.wav" -w "%{http_code}" -H "$H" -d '{"model":"kyutai-tts","input":"Plugin check as a file.","response_format":"wav"}' http://127.0.0.1:8195/v1/audio/speech)
c3=$(curl -s -o /dev/null -w "%{http_code}" -H "$H" -d '{"model":"kyutai-tts","input":"x","response_format":"pcm","temperature":0.9}' http://127.0.0.1:8195/v1/audio/speech)
m=$(curl -s http://127.0.0.1:8195/metrics | grep -c 'model="kyutai-tts"' || true)
kill $P; wait $P || true
echo "server: pcm $c1 ($(stat -c %s "$W/a.pcm") bytes), wav $c2, unsupported sampler $c3, metrics lines $m"
[ "$c1" = 200 ] && [ "$c2" = 200 ] && [ "$c3" = 400 ] && [ "$m" -gt 0 ] && [ "$(stat -c %s "$W/a.pcm")" -gt 48000 ]
echo PLUGIN_CHECK_PASS
