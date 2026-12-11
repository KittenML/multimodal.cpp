#!/usr/bin/env bash
# vieneu-v3-turbo plugin golden check through multimodal-cli (mm_model_load + mm_tts_submit).
# usage: golden_check.sh BUILD_DIR PACK_DIR [--write]
#   BUILD_DIR: root build with MM_MODELS containing vieneu (bin/multimodal-cli); PACK_DIR: tools/build_pack.sh output.
# Checks 8 fixed texts x seeded requests: sample count (= the LM codes; must match), PCM sha256 (matches on the
# hosts; a CPU with another libm/libsoxr SIMD path may differ in the last bit: reported as WARN, not FAIL), and the
# pack manifest sha256. --write regenerates tests/golden/vieneu/manifest.json.
set -euo pipefail
here=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd); root=$(cd "$here/../../../.." && pwd)
bld=${1:?BUILD_DIR}; pack=${2:?PACK_DIR}; mode=${3:-check}
man=$root/tests/golden/vieneu/manifest.json; lanes=$root/config/lanes.json
cli=$bld/bin/multimodal-cli; [[ -x $cli ]] || cli=$(find "$bld" -name multimodal-cli -type f -perm -u+x | head -1)
texts=("Xin chào, tôi là trợ lý giọng nói tiếng Việt."
       "Hôm nay trời đẹp quá, chúng ta đi dạo công viên nhé!"
       "Giá vàng sáng 13/11/2026 tăng 1,5% lên 82,3 triệu đồng mỗi lượng."
       "Bạn có muốn nghe lại thông tin chuyến bay không? [cười] Vâng."
       "Cuộc họp bắt đầu lúc 8 giờ 30.
Vui lòng đến sớm mười phút để chuẩn bị tài liệu."
       "Thủ đô Hà Nội có lịch sử hơn một nghìn năm, với nhiều di tích văn hoá nổi tiếng."
       "Ừ."
       "Email của tôi là hotro"$'\x40'"vieneu.vn, số điện thoại 0912 345 678.")
out=$(mktemp -d); trap 'rm -rf "$out"' EXIT
rows=()
for i in "${!texts[@]}"; do
  "$cli" --model vieneu-v3-turbo --pack "$pack" --lanes "$lanes" --options '{"workers":2,"solo_codec_threads":1}' \
    --text "${texts[$i]}" --seed $((1000 + i)) --format pcm --output "$out/$i.pcm" > "$out/$i.log" 2>&1 \
    || { cat "$out/$i.log"; echo "FAIL text $i: multimodal-cli"; exit 1; }
  n=$(( $(stat -c %s "$out/$i.pcm") / 2 )); h=$(sha256sum "$out/$i.pcm" | cut -d' ' -f1)
  rows+=("{\"i\": $i, \"seed\": $((1000 + i)), \"samples\": $n, \"pcm_sha256\": \"$h\"}")
done
packsha=$(sha256sum "$pack/manifest.json" | cut -d' ' -f1)
if [[ $mode == --write ]]; then
  mkdir -p "$(dirname "$man")"
  { echo '{"model": "vieneu-v3-turbo", "backend": "vcn-x86", "pack_manifest_sha256": "'$packsha'", "format": "pcm s16le 48 kHz mono", "rows": ['
    for k in "${!rows[@]}"; do sep=$([[ $k -lt $((${#rows[@]} - 1)) ]] && echo , || true); echo "  ${rows[$k]}$sep"; done
    echo ']}'; } > "$man"
  echo "wrote $man"; exit 0
fi
python3 - "$man" "$packsha" "${rows[@]}" <<'PY'
import json, sys
man = json.load(open(sys.argv[1])); packsha = sys.argv[2]; got = [json.loads(r) for r in sys.argv[3:]]
fail = warn = 0
if man['pack_manifest_sha256'] != packsha:
    print(f"FAIL pack manifest sha256 {packsha} != golden {man['pack_manifest_sha256']}"); fail += 1
for g, w in zip(got, man['rows']):
    if g['samples'] != w['samples']:
        print(f"FAIL text {g['i']}: samples {g['samples']} != golden {w['samples']}"); fail += 1
    elif g['pcm_sha256'] != w['pcm_sha256']:
        print(f"WARN text {g['i']}: same length, PCM bytes differ from the golden host"); warn += 1
print(json.dumps({'texts': len(got), 'fail': fail, 'warn_bytes': warn, 'verdict': 'PASS' if not fail else 'FAIL'}))
sys.exit(1 if fail else 0)
PY
