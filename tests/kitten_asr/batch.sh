#!/usr/bin/env bash
# Arguments: SDK prefix, a decoder, its encoder, 0 (CPU) or 1 (GPU), and a 16-bit 16 kHz mono WAV with speech.
set -euo pipefail
sdk=${1:?SDK prefix required}; decoder=${2:?decoder required}; encoder=${3:?encoder required}; gpu=${4:?0 or 1}; wav=${5:?WAV required}
dir=$(cd "$(dirname "$0")" && pwd)
tmp=$(mktemp -d); trap 'rm -rf "$tmp"' EXIT
gcc "$dir/batch.c" -I "$sdk/include" -L "$sdk/lib" -Wl,-rpath,"$sdk/lib" -lkasr -o "$tmp/t"
"$tmp/t" "$decoder" "$encoder" "$gpu" "$wav"
