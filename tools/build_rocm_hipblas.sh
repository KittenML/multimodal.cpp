#!/usr/bin/env bash
# Release CI, inside the pinned ROCm image: replace its hipBLAS with the same source built without rocSOLVER.
# No engine calls a solver, and AMD's build makes every package carry that library (730 MiB of the download).
set -euo pipefail

commit=c4f9ec1bc0ef795b21830887ef76e9d87823d98f # tag rocm-7.2.4, the image's ROCm
source=$(mktemp -d)
git init -q "$source"
git -C "$source" fetch -q --depth 1 https://github.com/ROCm/hipBLAS.git "$commit"
git -C "$source" checkout -q FETCH_HEAD
cmake -S "$source" -B "$source/build" -G Ninja -DCMAKE_BUILD_TYPE=Release -DBUILD_WITH_SOLVER=OFF \
  -DCMAKE_PREFIX_PATH=/opt/rocm -DCMAKE_CXX_COMPILER=g++
cmake --build "$source/build"

installed=$(readlink -f /opt/rocm/lib/libhipblas.so)
built=$(find "$source/build/library/src" -type f -name 'libhipblas.so.*')
soname() { readelf -d "$1" | grep -o 'soname: \[[^]]*' ; }
if [[ $(soname "$built") != "$(soname "$installed")" ]]; then
  echo "error: the built hipBLAS has another soname than $installed; update the pinned commit" >&2
  exit 1
fi
strip --strip-unneeded "$built"
cp "$built" "$installed"
# As AMD's: find rocBLAS beside itself. The build tree's RUNPATH names /opt/rocm, which users do not have, and the
# build image does, so only a machine without ROCm shows it.
patchelf --force-rpath --set-rpath '$ORIGIN' "$installed"
