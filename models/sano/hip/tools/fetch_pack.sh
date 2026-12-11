#!/usr/bin/env bash
# Fetch the Sano "amy" pack for the HIP backend into DIR (weights + config from HF at the pinned revision, eSpeak-ng
# 0.2.4 library/data from the espeakng-loader wheel; GPL distribution only). Usage: fetch_pack.sh DIR [PYTHON]
# Layout: DIR/{amy-f32.gguf,config.json,libespeak-ng.so,espeak-ng-data/} (espeak-ng-data also holds an
# espeak-ng-data -> data link, so both eSpeak path conventions resolve). Hashes are checked.
set -euo pipefail
d=${1:?usage: fetch_pack.sh DIR [PYTHON]}; py=${2:-python3}
rev=4a8194aa1dd958033ee449b3ad30c37e536b216e
mkdir -p "$d"
[ -f "$d/amy-f32.gguf" ] || curl -sSfL -o "$d/amy-f32.gguf" https://huggingface.co/ampixa/sanoTTS/resolve/$rev/gguf/amy/amy-f32.gguf
[ -f "$d/config.json" ] || curl -sSfL -o "$d/config.json" https://huggingface.co/ampixa/sanoTTS/resolve/$rev/gguf/amy/config.json
( cd "$d" && printf '%s\n' "d0e0a8dc2d2a1eab15e1093d3fcfe9cb3cad03e36a7e890487b75480312dcf2a  amy-f32.gguf" \
  "f974432ca8bab93ea07abcee768c649a4e4ee0cfe1b1e88efa886e68702073a4  config.json" | sha256sum -c - )
[ -x "$d/.venv/bin/python" ] || "$py" -m venv "$d/.venv"
"$d/.venv/bin/pip" install -q espeakng-loader==0.2.4
pkg=$("$d/.venv/bin/python" -c 'import espeakng_loader,os;print(os.path.dirname(espeakng_loader.__file__))')
echo "b15ce0803b26254e8a0d088c6b9281a2637b2b02613147cc320cfdefaf2c3ccf  $pkg/libespeak-ng.so" | sha256sum -c -
ln -sfn "$pkg/libespeak-ng.so" "$d/libespeak-ng.so"
rm -rf "$d/espeak-ng-data" && mkdir -p "$d/espeak-ng-data"
for f in "$pkg"/espeak-ng-data/*; do ln -sfn "$f" "$d/espeak-ng-data/"; done
ln -sfn "$pkg/espeak-ng-data" "$d/espeak-ng-data/espeak-ng-data"
echo "PACK_OK $d"
