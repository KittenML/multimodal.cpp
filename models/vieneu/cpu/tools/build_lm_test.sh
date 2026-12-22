#!/usr/bin/env bash
# Build the VieNeu CPU LM engine (run on the rented Zen 2 host, never on the laptop).
set -euo pipefail
here=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
out=${1:-$here/build}
mkdir -p "$out"
g++ -O3 -std=c++17 -march=znver2 -mavx2 -mfma -mmwaitx -ffp-contract=off -fno-math-errno -fPIC -shared -pthread \
    -Wall -Wno-unused-function -o "$out/libmm_vieneu_cpu.so" "$here/../vieneu_cpu.cpp" "$here/../vcpk.cc"
echo "built $out/libmm_vieneu_cpu.so"
