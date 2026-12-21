#!/bin/bash
# Build vieneu-phone-cli for x86 (validation), aarch64-linux (qemu parity) and Android arm64 (phones). Build host only.
set -eu
repo=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../../../.." && pwd)
SRC=${SRC:-"$repo"}
OUT=${OUT:-build/vieneu-arm}; mkdir -p "$OUT/x86" "$OUT/a64" "$OUT/android"
NDK=${ANDROID_NDK:-android/android-ndk-r27d}; NB=$NDK/toolchains/llvm/prebuilt/linux-x86_64/bin
ORT=${ORT:-deps/ort}; V=1.24.4
M=$SRC/models/vieneu
CXXF="-O3 -std=c++17 -ffp-contract=off -fno-math-errno -pthread -Wall -Wno-unused-function -Wno-sign-compare"
FILES="$M/arm/tools/vieneu_phone_cli.cpp $M/cpu/vieneu_cpu.cpp $M/cpu/vcpk.cc"
what=${1:-all}
if [ $what = all ] || [ $what = x86 ]; then
  g++ $CXXF -mavx2 -mfma -I$ORT/onnxruntime-linux-x64-$V/include -o $OUT/x86/vieneu-phone-cli $FILES \
      -L$ORT/onnxruntime-linux-x64-$V/lib -lonnxruntime -Wl,-rpath,$ORT/onnxruntime-linux-x64-$V/lib
  echo built x86
fi
if [ $what = all ] || [ $what = a64 ]; then
  aarch64-linux-gnu-g++ $CXXF -march=armv8.2-a+dotprod -I$ORT/onnxruntime-linux-aarch64-$V/include -o $OUT/a64/vieneu-phone-cli $FILES \
      -L$ORT/onnxruntime-linux-aarch64-$V/lib -lonnxruntime
  echo built a64
fi
if [ $what = all ] || [ $what = android ]; then
  $NB/aarch64-linux-android29-clang++ $CXXF -march=armv8.2-a+dotprod -I$ORT/android/headers -o $OUT/android/vieneu-phone-cli $FILES \
      -L$ORT/android/jni/arm64-v8a -lonnxruntime -static-libstdc++ -Wl,-z,max-page-size=16384
  cp $ORT/android/jni/arm64-v8a/libonnxruntime.so $OUT/android/
  $NB/llvm-strip $OUT/android/vieneu-phone-cli
  file $OUT/android/vieneu-phone-cli
  echo built android
fi
sha256sum $OUT/*/vieneu-phone-cli 2>/dev/null
