#!/bin/bash
# Build libvck.so (and the bench-only kt2n comparator) for one GPU arch. Run on a build/GPU host, never the laptop.
#   CUDA: ARCH=86 ./build.sh            (RTX 3060 = sm_86)
#   HIP : VCK_HIP=1 ARCH=gfx1100 ./build.sh   (RX 7900 XTX)
# No fast-math, no FMA contraction beyond the explicit fmaf() calls (-fmad=false / -ffp-contract=off keep a*b+c
# unfused where the source writes it unfused, so the arithmetic is the one written).
# Every .cu compiles to its own object in parallel (the conv family is split per tap count), then one link.
# This script is the bench/dev build; the engine build is CMake (kernels/gpu/*/CMakeLists.txt) with the same flags.
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
OUT="${OUT:-$HERE/../../tools/bench/gpu/build}"
ARCH="${ARCH:-86}"
mkdir -p "$OUT/obj"
SRCS="$(ls "$HERE"/conv/*.cu) $HERE/rnn/vck_lstm.cu $HERE/norm/vck_norm.cu"
pids=()
objs=()
for f in $SRCS; do
  o="$OUT/obj/$(basename "${f%.cu}").o"
  objs+=("$o")
  if [ -z "${VCK_HIP:-}" ]; then
    ${NVCC:-nvcc} -O3 -std=c++17 -gencode arch=compute_${ARCH},code=sm_${ARCH} -Xcompiler -fPIC -fmad=false \
      -Xptxas -v ${EXTRA_FLAGS:-} -c -o "$o" "$f" 2> "$o.log" &
  else
    hipcc -O3 -std=c++17 --offload-arch="$ARCH" -fPIC -ffp-contract=off -DVCK_HIP=1 ${EXTRA_FLAGS:-} -x hip -c -o "$o" "$f" \
      2> "$o.log" &
  fi
  pids+=($!)
done
rc=0
for p in "${pids[@]}"; do wait "$p" || rc=1; done
cat "$OUT"/obj/*.o.log > "$OUT/ptxas.log"
if [ $rc -ne 0 ]; then grep -h -B2 -A6 -i "error" "$OUT"/obj/*.o.log | head -60; exit 1; fi
if [ -z "${VCK_HIP:-}" ]; then
  ${NVCC:-nvcc} -shared -o "$OUT/libvck.so" "${objs[@]}"
  ${NVCC:-nvcc} -O3 -std=c++17 -gencode arch=compute_${ARCH},code=sm_${ARCH} -Xcompiler -fPIC -shared \
    -o "$OUT/libkt2nref.so" "$HERE/../../tools/bench/gpu/kt2n_conv_ref.cu"
  ${NVCC:-nvcc} -O3 -std=c++17 -gencode arch=compute_${ARCH},code=sm_${ARCH} -fmad=false -o "$OUT/vck_test" \
    "$HERE/tests/vck_test.cu" -L"$OUT" -lvck -Xlinker -rpath -Xlinker '$ORIGIN'
else
  hipcc -shared -fPIC --offload-arch="$ARCH" -o "$OUT/libvck.so" "${objs[@]}"
  hipcc -O3 -std=c++17 --offload-arch="$ARCH" -ffp-contract=off -DVCK_HIP=1 -x hip -o "$OUT/vck_test" \
    "$HERE/tests/vck_test.cu" -L"$OUT" -lvck -Wl,-rpath,'$ORIGIN' 2> "$OUT/vck_test.log"
fi
echo "built $OUT/libvck.so"
