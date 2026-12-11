#!/usr/bin/env bash
# Build the VieNeu plugin and its validation tools on x86 Linux.
#   ANDROID_NDK=android/android-ndk-r27d ORT_ANDROID=deps/ort/android \
#   ORT_A64=deps/ort/onnxruntime-linux-aarch64-1.24.4 bash build_plugin.sh [x86|android|a64|all]
#  x86     : vn-prompt-test (prompt port parity tool, host)
#  android : libmultimodal.so (preset android-arm64, MM_MODELS="stub;vieneu") + vieneu-bench, vn-prompt-test (arm64)
#  a64     : the same for aarch64 Linux (qemu-user parity on the build host)
set -euo pipefail
repo=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../../../.." && pwd)
SRC=$(realpath -m "${SRC:-$repo}")
OUT=$(realpath -m "${OUT:-build/vieneu-arm}")
JOBS=${JOBS:-$(nproc)}
NDK=$(realpath -m "${ANDROID_NDK:-android/android-ndk-r27d}")
NB=$NDK/toolchains/llvm/prebuilt/linux-x86_64/bin
ORT_ANDROID=$(realpath -m "${ORT_ANDROID:-deps/ort/android}")
ORT_A64=$(realpath -m "${ORT_A64:-deps/ort/onnxruntime-linux-aarch64-1.24.4}")
SEAG2P_ANDROID=$(realpath -m "${SEAG2P_ANDROID:-deps/sea-g2p/android}")
SEAG2P_A64=$(realpath -m "${SEAG2P_A64:-deps/sea-g2p/a64}")
M=$SRC/models/vieneu/arm
JL=$SRC/core/src/registry/json_lite.cc
what=${1:-all}
mkdir -p $OUT/x86 $OUT/android $OUT/a64
if [[ $what == all || $what == x86 ]]; then
  g++ -O2 -std=c++20 -ffp-contract=off -I$SRC/core/include -o $OUT/x86/vn-prompt-test $M/tools/vn_prompt_test.cc $M/vn_prompt.cc $JL
  echo "built x86 vn-prompt-test"
fi
if [[ $what == all || $what == android ]]; then
  B=$OUT/android/cmake
  ( cd $SRC && ANDROID_NDK=$NDK cmake --preset android-arm64 -B $B -DMM_MODELS="stub;vieneu" -DMM_VIENEU_ORT_DIR=$ORT_ANDROID \
      -DMM_VIENEU_SEAG2P_DIR=$SEAG2P_ANDROID \
      -DCMAKE_BUILD_TYPE=Release > $OUT/android/configure.log 2>&1 ) || { tail -40 $OUT/android/configure.log; exit 1; }
  cmake --build $B --target multimodal_core --parallel $JOBS > $OUT/android/build.log 2>&1 || { grep -n -B2 -A12 'error' $OUT/android/build.log | head -80; exit 1; }
  LIB=$(find $B -name 'libmultimodal.so' -type f | head -1)
  cp $LIB $OUT/android/libmultimodal.so
  CXX="$NB/aarch64-linux-android24-clang++ -O2 -std=c++20 -ffp-contract=off -I$SRC/core/include -static-libstdc++ -Wl,-z,max-page-size=16384"
  $CXX -o $OUT/android/vieneu-bench $M/tools/vieneu_bench.cc $JL -L$OUT/android -lmultimodal -Wl,-rpath-link,$ORT_ANDROID/jni/arm64-v8a
  $CXX -o $OUT/android/vn-prompt-test $M/tools/vn_prompt_test.cc $M/vn_prompt.cc $JL
  cp $ORT_ANDROID/jni/arm64-v8a/libonnxruntime.so $OUT/android/
  $NB/llvm-strip --strip-unneeded $OUT/android/libmultimodal.so $OUT/android/vieneu-bench $OUT/android/vn-prompt-test
  $NB/llvm-readelf -dW $OUT/android/libmultimodal.so | grep -E 'NEEDED|SONAME'
  echo "built android"
fi
if [[ $what == all || $what == a64 ]]; then
  B=$OUT/a64/cmake
  cat > $OUT/a64/toolchain.cmake <<'EOF'
set(CMAKE_SYSTEM_NAME Linux)
set(CMAKE_SYSTEM_PROCESSOR aarch64)
set(CMAKE_C_COMPILER aarch64-linux-gnu-gcc)
set(CMAKE_CXX_COMPILER aarch64-linux-gnu-g++)
set(CMAKE_FIND_ROOT_PATH /usr/aarch64-linux-gnu)
set(CMAKE_FIND_ROOT_PATH_MODE_PROGRAM NEVER)
EOF
  cmake -S $SRC -B $B -G Ninja -DCMAKE_TOOLCHAIN_FILE=$OUT/a64/toolchain.cmake -DCMAKE_BUILD_TYPE=Release -DMM_GPU=OFF \
    -DMM_CPU_ISA=NEON -DMM_MODELS="stub;vieneu" -DMM_WITH_TTS08=OFF -DMM_VIENEU_ORT_DIR=$ORT_A64 -DENABLE_CUDA=OFF \
    -DMM_VIENEU_SEAG2P_DIR=$SEAG2P_A64 \
    -DENABLE_NATIVE_ARCH=OFF -DKITTEN_BUILD_PYTHON_MODULE=OFF -DKITTEN_BUILD_EXTRAS=OFF > $OUT/a64/configure.log 2>&1 \
    || { tail -40 $OUT/a64/configure.log; exit 1; }
  cmake --build $B --target multimodal_core --parallel $JOBS > $OUT/a64/build.log 2>&1 || { grep -n -B2 -A12 'error' $OUT/a64/build.log | head -80; exit 1; }
  LIB=$(find $B -name 'libmultimodal.so*' -type f | head -1)
  cp $LIB $OUT/a64/libmultimodal.so
  aarch64-linux-gnu-g++ -O2 -std=c++20 -ffp-contract=off -I$SRC/core/include -o $OUT/a64/vieneu-bench $M/tools/vieneu_bench.cc $JL \
    -L$OUT/a64 -lmultimodal -Wl,-rpath-link,$ORT_A64/lib -pthread
  echo "built a64"
fi
sha256sum $OUT/*/libmultimodal.so $OUT/*/vieneu-bench $OUT/*/vn-prompt-test 2>/dev/null || true
