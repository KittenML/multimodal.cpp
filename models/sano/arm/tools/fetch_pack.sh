#!/usr/bin/env bash
# Fetch the Sano "amy" pack for the ARM backend (and its x86 check build) into DIR: weights + config from HF at the
# pinned revision (the board's file), eSpeak-ng from the espeakng-loader 0.2.4 wheel (GPL distribution only).
# Layout: DIR/{amy-f32.gguf,config.json,libespeak-ng.so,espeak-ng-data/}. Hashes are checked.
# Optional: DIR/amy-f32-packed.gguf (pre-packed weights, same bytes) = sano-phone-cli --model DIR/amy-f32.gguf
#   --config DIR/config.json --write-packed DIR/amy-f32-packed.gguf (sha256 81870671...).
# Usage: fetch_pack.sh DIR [PYTHON]   (same pins as models/sano/hip/tools/fetch_pack.sh)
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
ln -sfn "$pkg/libespeak-ng.so" "$d/libespeak-ng.so"
ln -sfn "$pkg/espeak-ng-data" "$d/espeak-ng-data"
echo "PACK_OK $d"
