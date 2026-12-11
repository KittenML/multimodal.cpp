#!/usr/bin/env bash
# Quick standalone build of turbo_cli (no CMake, no core library) for parity work on a rented host.
set -euo pipefail
here=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
root=$(cd "$here/../../.." && pwd)
out=${1:-$here/build}
mkdir -p "$out"
FLAGS=(-O3 -mavx2 -mfma -mf16c -fno-math-errno -ffp-contract=off -pthread -std=c++20 -Wall -Wno-unused-function
       -Wno-sign-compare -I"$root" -I"$root/core/include" -I"$here/src")
objs=()
for f in "$here"/src/*.cc "$here"/tools/turbo_cli.cc; do
  o="$out/$(basename "$f" .cc).o"; objs+=("$o")
  g++ "${FLAGS[@]}" -c "$f" -o "$o" &
done
wait
g++ "${FLAGS[@]}" -o "$out/turbo_cli" "${objs[@]}"
echo built "$out/turbo_cli"
