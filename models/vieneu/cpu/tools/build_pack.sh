#!/usr/bin/env bash
# Build the vieneu-v3-turbo CPU pack directory from the pinned vendor assets.
# usage: build_pack.sh OUT_DIR ASSETS VENDOR_SRC [VENDOR_PY=python3] [TOOLS_PY=python3] [SEA_DIR]
# The vendor venv (torch, perth, numpy) runs the voices and Perth converters; TOOLS_PY (onnx, numpy) the LM and
# codec converters. Writes manifest.json with the sha256 of every file (mm_model_desc.sha256 checks it).
set -euo pipefail
here=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
out=${1:?OUT_DIR}; assets=${2:?ASSETS}; src=${3:?VENDOR_SRC}
vpy=${4:-python3}; tpy=${5:-python3}; sea=${6:-}
mkdir -p "$out"
"$tpy" "$here/convert_pack.py" --onnx-dir "$assets/model/onnx_update" --out "$out/vieneu-cpu.vcpk"
"$tpy" "$here/convert_codec.py" --onnx "$assets/codec/moss_audio_tokenizer_decode_step.onnx" --out "$out/moss-codec.vcpk"
"$vpy" "$here/convert_voices.py" --source "$src" --assets "$assets" --out-dir "$out"
"$vpy" "$here/convert_perth.py" --out "$out/perth.vcpk"
cp "$assets/model/onnx_update/tokenizer.json" "$out/tokenizer.json"
if [[ -z "$sea" ]]; then sea=$(mktemp -d); PYTHON="$tpy" bash "$here/../frontend/prepare_sea_g2p.sh" "$sea" >/dev/null; fi
cp "$sea/sea_g2p.bin" "$out/sea_g2p.bin"
( cd "$out" && "$tpy" - <<'PY'
import hashlib, json, os
files = sorted(f for f in os.listdir('.') if f != 'manifest.json')
m = {'model': 'vieneu-v3-turbo', 'model_revision': '61b85e3d937fbbacb387714180e8182823512523',
     'vendor_code_revision': '22dd2ef2a89bba24a77da6dbc84c75f7f4fda05b',
     'codec_onnx_revision': 'ceff0d0749bfb3fa2d61149794ec6feef0d1e1ae', 'sea_g2p': '0.9.1', 'resemble_perth': '1.0.1',
     'files': {f: hashlib.sha256(open(f, 'rb').read()).hexdigest() for f in files}}
open('manifest.json', 'w').write(json.dumps(m, indent=1) + '\n')
print(hashlib.sha256(open('manifest.json', 'rb').read()).hexdigest(), 'manifest.json')
PY
)
