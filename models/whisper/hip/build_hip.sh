#!/usr/bin/env bash
# Standalone build of the Whisper HIP engine (lane C ABI vcwhisper.h + vcw_cli): the parity reference for the
# Multimodal.cpp plugin build (CMake, MM_GPU=HIP, MM_MODELS=whisper). ROCm host only.  usage: build_hip.sh [gfx1100] [outdir]
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
root=$(cd "$here/../../.." && pwd)
arch=${1:-gfx1100}
out=${2:-$here/build}
mkdir -p "$out"
HIPCC=${HIPCC:-/opt/rocm/bin/hipcc}
flags=(-O3 -std=c++17 -fPIC -Xarch_host -mavx2 -Xarch_host -mfma --offload-arch="$arch" -I"$here" -I/opt/rocm/include -Wno-unused-result -DVCW_STANDALONE_ABI)
"$HIPCC" "${flags[@]}" -c "$root/kernels/hip/whisper/whisper_kernels.hip" -o "$out/whisper_kernels.o"
"$HIPCC" "${flags[@]}" -x hip -c "$here/engine.cc" -o "$out/engine.o"
"$HIPCC" -shared -fPIC --offload-arch="$arch" "$out/whisper_kernels.o" "$out/engine.o" -o "$out/libvcwhisper.so" -L/opt/rocm/lib -lhipblas -lhipblaslt -Wl,-rpath,/opt/rocm/lib
"$HIPCC" -O2 -std=c++17 -I"$here" "$here/tools/vcw_cli.cc" -o "$out/vcw_cli" -L"$out" -lvcwhisper -Wl,-rpath,"$out" -lpthread
echo "built $out/libvcwhisper.so $out/vcw_cli"
