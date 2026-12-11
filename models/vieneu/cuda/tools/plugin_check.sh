#!/usr/bin/env bash
# Plugin check for vieneu-v3-turbo / vck-cuda (the PLUGIN READY test; core/INTEGRATION.md section 3 gate 5).
# usage: plugin_check.sh <build dir> <asset dir> [src dir] [port]
#   asset dir: pack.bin (tools/convert_pack.py), libsea_g2p_rs.so + sea_g2p.bin (sea-g2p C ABI), perth.bin +
#              libsoxr.so.0 (tools/convert_perth.py + python-soxr's libsoxr); tools/host_setup.sh makes all of them.
# Checks: multimodal-server loads the plugin through multimodal.h (lanes.json backend vck-cuda), serves /v1/audio/speech,
# returns plausible audio, seeded requests are byte-identical alone and among 15 concurrent requests, /metrics works.
set -uo pipefail
B=${1:?build dir}; A=${2:?asset dir}; SRC=${3:-$(cd "$(dirname "$0")/../../../.." && pwd)}; PORT=${4:-8195}
W=$(mktemp -d /var/tmp/vn-check.XXXXXX)
cat > "$W/cfg.json" <<JSON
{"engines": {"gpu0": {"device_kind": "cuda", "device": 0, "lane": "nvidia-rtx3060", "lanes_json": "$SRC/config/lanes.json"}},
 "models": [{"name": "vieneu-v3-turbo", "backend": "multimodal", "engine": "gpu0", "plugin": "vieneu-v3-turbo", "pack": "$A/pack.bin",
   "options": {"bmax": 16, "g2p_library": "$A/libsea_g2p_rs.so", "g2p_dict": "$A/sea_g2p.bin", "perth_dir": "$A"},
   "default_voice": "Hải Đăng", "max_inflight": 64, "max_queue": 64, "queue_timeout_ms": 120000}]}
JSON
NVIDIA_TF32_OVERRIDE=0 "$B/bin/multimodal-server" --config "$W/cfg.json" --host 127.0.0.1 --port "$PORT" > "$W/server.log" 2>&1 &
SP=$!
fail() { echo "PLUGIN-CHECK FAIL: $*"; tail -5 "$W/server.log"; kill $SP 2>/dev/null; exit 1; }
for i in $(seq 1 240); do curl -s -o /dev/null -w "%{http_code}" "http://127.0.0.1:$PORT/ready" | grep -q 200 && break; sleep 0.5; done
curl -s "http://127.0.0.1:$PORT/v1/models/vieneu-v3-turbo" | grep -q '"engine_backend":"vck-cuda"' || fail "model not served by vck-cuda"
req() { curl -s -X POST "http://127.0.0.1:$PORT/v1/audio/speech" -H "Content-Type: application/json" \
  -d "{\"model\":\"vieneu-v3-turbo\",\"input\":\"$1\",\"voice\":\"Hải Đăng\",\"response_format\":\"pcm\",\"seed\":$2}" -o "$3" -w "%{http_code}"; }
T="Xin chào các bạn, hôm nay trời đẹp quá, chúng ta cùng đi dạo công viên nhé."
[ "$(req "$T" 7 "$W/a.pcm")" = 200 ] || fail "request failed"
n=$(stat -c %s "$W/a.pcm"); [ "$n" -gt 96000 ] && [ "$n" -lt 1920000 ] || fail "implausible audio length $n bytes"
for i in $(seq 1 15); do req "Đây là câu thử nghiệm số $i, để kiểm tra lô xử lý đồng thời." $((100 + i)) "$W/bg$i.pcm" > /dev/null & done
sleep 0.05
req "$T" 7 "$W/b.pcm" > /dev/null
wait $(jobs -p | grep -v "^$SP$") 2>/dev/null
cmp -s "$W/a.pcm" "$W/b.pcm" || fail "seeded output differs alone vs under load"
curl -s "http://127.0.0.1:$PORT/metrics" | grep -q 'mm_requests_inflight' || fail "/metrics"
kill $SP; wait $SP 2>/dev/null
echo "PLUGIN-CHECK PASS ($((n / 96000)).$(( (n % 96000) * 10 / 96000 )) s audio, seeded bytes identical alone vs 15 concurrent)"
rm -rf "$W"
