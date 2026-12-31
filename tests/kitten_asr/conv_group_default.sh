#!/usr/bin/env bash
# Arguments: SDK prefix, a BF16 decoder, its encoder, and the device: cpu, cuda, rocm or metal.
# On rocm the pack must be Tiny or Small Enhanced: Medium, INT8 and INT4 keep whole convolutions there and report 0.
set -euo pipefail
sdk=${1:?SDK prefix required}; decoder=${2:?decoder required}; encoder=${3:?encoder required}; device=${4:?cpu|cuda|rocm|metal}
dir=$(cd "$(dirname "$0")" && pwd)
case $device in
  cuda) gpu=1; want=0 ;;   # grouping changed BF16 transcripts: whole-clip convolutions
  rocm) gpu=1; want=-4 ;;  # one block at a time
  metal) gpu=1; want=-2 ;;
  cpu) gpu=0; case $(uname -m) in aarch64|arm64) want=1 ;; *) want=-3 ;; esac ;;
  *) echo "unknown device $device"; exit 2 ;;
esac
tmp=$(mktemp -d); trap 'rm -rf "$tmp"' EXIT
gcc "$dir/conv_group_default.c" -I "$sdk/include" -L "$sdk/lib" -Wl,-rpath,"$sdk/lib" -lkasr -o "$tmp/t"
"$tmp/t" "$decoder" "$encoder" "$gpu" "$want"
