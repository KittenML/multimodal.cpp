#!/usr/bin/env bash
set -euo pipefail

destination=${1:?usage: build_qwen_tts_sdk.sh PREFIX cpu|cuda|rocm|metal|android [GPU_ARCH, or for cuda GGML_PREFIX]}
backend=${2:?select a backend}
arch=${3:-}
tool_dir=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
host_os=$(uname -s)
flags=(-DQWEN_SHARED=ON -DGGML_NATIVE=OFF -DGGML_BLAS=ON -DBUILD_SHARED_LIBS=OFF
       -DGGML_BACKEND_DL=OFF -DCMAKE_POSITION_INDEPENDENT_CODE=ON)
case "$backend" in
  cpu) ;;
  cuda)
    # Linux CUDA links the package's shared ggml, where the GPU kernels are.
    ggml=$(cd "${3:?cuda needs the shared ggml prefix}" && pwd)
    flags+=("-DCMAKE_PREFIX_PATH=$ggml")
    ;;
  rocm)
    rocm=${ROCM_PATH:-/opt/rocm}
    flags+=(-DGGML_HIP=ON "-DCMAKE_PREFIX_PATH=$rocm"
            "-DCMAKE_HIP_COMPILER=$rocm/llvm/bin/clang++" "-DCMAKE_HIP_COMPILER_ROCM_ROOT=$rocm")
    if [[ -n "$arch" ]]; then flags+=("-DCMAKE_HIP_ARCHITECTURES=$arch"); fi
    ;;
  metal)
    flags+=(-DGGML_METAL=ON)
    ;;
  android)
    ndk=${ANDROID_NDK:?set ANDROID_NDK}
    flags+=("-DCMAKE_TOOLCHAIN_FILE=$ndk/build/cmake/android.toolchain.cmake"
            -DANDROID_ABI=arm64-v8a -DANDROID_PLATFORM=android-24 -DANDROID_STL=c++_static
            -DANDROID_SUPPORT_FLEXIBLE_PAGE_SIZES=ON -DGGML_OPENMP=OFF -DGGML_BLAS=OFF -DGGML_LLAMAFILE=ON
            -DGGML_NATIVE=OFF -DGGML_CPU_ARM_ARCH=armv8.2-a+dotprod+fp16)
    ;;
  *) printf 'unsupported Qwen3-TTS backend %s\n' "$backend" >&2; exit 2 ;;
esac

mkdir -p "$destination"
prefix=$(cd "$destination" && pwd)
revision=2edb35f87b709a070b2d5379f77e5c52a1daa585
ggml_revision=ef4555b7aede4467a5de803b103615e0a5f30dd8
source=$(mktemp -d)
trap 'rm -rf -- "$source"' EXIT
git -C "$source" init -q
git -C "$source" fetch --depth=1 https://github.com/ServeurpersoCom/qwentts.cpp.git "$revision"
git -C "$source" checkout -q --detach FETCH_HEAD
if [[ $backend != cuda ]]; then
  git -C "$source" submodule update --init --recursive --depth=1
  test "$(git -C "$source/ggml" rev-parse HEAD)" = "$ggml_revision"
fi
git -C "$source" apply "$tool_dir/qwen_tts_min_new_tokens.patch"
git -C "$source" apply "$tool_dir/qwen_tts_greedy_repetition.patch"
git -C "$source" apply "$tool_dir/qwen_tts_reference_codec_tail.patch"
# A code is drawn from the kept candidates also when the random number is 1 or above the sum of their probabilities.
git -C "$source" apply "$tool_dir/qwen_tts_sampler_draw.patch"
# VoiceDesign also takes a recording and its words, with no speaker embedding: the server gives it the first part of a
# long text, so that the later parts keep its voice.
git -C "$source" apply "$tool_dir/qwen_tts_design_continue.patch"
if [[ $backend == android ]]; then
  # Android arm64 CPU (baseline ARMv8.0 ISA, every arm64 phone loads it): NEON codec conv1d and snake, NEON talker
  # V transpose; llamafile SGEMM is set with the android flags above. The 64-step talker KV window is applied with
  # the Android memory patches below, rebased on the growing KV cache (qwen_tts_cpu_kv_window.patch does not apply
  # after qwen_tts_kv_grow.patch).
  git -C "$source/ggml" apply "$tool_dir/qwen_tts_ggml_android_neon.patch"
fi
if [[ $backend == cuda || $backend == rocm || $backend == metal ]]; then
  # Keep the 594 MiB text embedding table in host memory (one get_rows per prompt); on Metal it stays a file mapping.
  git -C "$source" apply "$tool_dir/qwen_tts_host_text_embedding.patch"
fi
if [[ $backend == metal ]]; then
  # Compile the Metal kernels a graph uses, not all of them at a first start. Made for ggml 4b32604, hence -C1.
  git -C "$source/ggml" apply -C1 "$tool_dir/ggml_metal_on_demand.patch"
  # No tensor API where it cannot take bfloat: the first iOS 26.0, whose tensor matmuls return wrong values.
  git -C "$source/ggml" apply -C1 "$tool_dir/ggml_metal_tensor_bfloat.patch"
  # A graph the GPU could not run (out of memory) fails its own request, and the next one runs.
  git -C "$source/ggml" apply -C2 "$tool_dir/ggml_metal_report_failure.patch"
fi
if [[ $backend == cpu || $backend == android ]]; then
  # aarch64 NEON: BF16 weights x F32 activations (ggml's BF16 dot is scalar there and rounds activations to BF16);
  # bit-identical to the F32 talker's GEMVs at half the weight bytes. Compiled out on x86.
  git -C "$source/ggml" apply "$tool_dir/qwen_tts_ggml_cpu_bf16_f32.patch"
fi
if [[ $backend == cpu && $host_os == Darwin ]]; then
  # Talker KV cache (896 MiB F32): fresh zero-fill pages instead of a memset, resident only as positions are reached.
  git -C "$source" apply "$tool_dir/qwen_tts_cpu_lazy_kv.patch"
  git -C "$source" apply "$tool_dir/qwen_tts_cpu_lazy_kv_darwin.patch"
fi
if [[ $backend == cpu ]]; then
  # CPU kernels (x86 AVX2+FMA paths, compiled out elsewhere): codec conv1d as a direct GEMM, 8x8 transposed copy.
  git -C "$source/ggml" apply "$tool_dir/qwen_tts_ggml_cpu_conv1d.patch"
  git -C "$source/ggml" apply "$tool_dir/qwen_tts_ggml_cpu_transpose.patch"
  # aarch64 NEON versions of both (8x12 conv1d register tile, 4x4 transposed copy; compiled out on x86).
  git -C "$source/ggml" apply "$tool_dir/qwen_tts_ggml_cpu_neon.patch"
  if [[ $(uname -m) != x86_64 ]]; then
    # MM_QWEN_TTS_CPU_THREADS override; Apple silicon (no SMT, mixed core tiers) picks its own default. x86-64 takes
    # qwen_tts_cpu_threads.patch (same override, no Apple branch) in its own block, under the ABI 7 options patch.
    git -C "$source" apply "$tool_dir/qwen_tts_cpu_threads_arm64.patch"
  fi
fi
if [[ $backend == rocm || $backend == metal ]]; then
  # BF16 talker with F32 activations and accumulation: the F32 GGUF's arithmetic at half the device memory.
  # Metal turns it on for Base only (qwen_tts_metal_memory.patch); CustomVoice keeps bfloat activations there.
  git -C "$source" apply "$tool_dir/qwen_tts_rocm_bf16_f32_acc.patch"
fi
if [[ $backend == metal || ( $backend == cpu && ( $host_os == Linux || $host_os == Darwin ) ) ]]; then
  git -C "$source" apply "$tool_dir/qwen_tts_cpu_mapped_weights.patch"
  if [[ $backend == metal ]]; then
    # Weights in GPU-private buffers and the checkpoint pages the copies read dropped (both default on Metal);
    # BF16 weights flagged for F32 accumulation take the F32 kernels' half tiles (bit-identical to the F32 GGUF).
    git -C "$source" apply "$tool_dir/qwen_tts_metal_memory.patch"
    git -C "$source/ggml" apply "$tool_dir/qwen_tts_ggml_metal_bf16_f32_math.patch"
    git -C "$source/ggml" apply "$tool_dir/qwen_tts_ggml_metal_private_buffer_type.patch"
  fi
elif [[ $host_os == Linux && ( $backend == cuda || $backend == rocm ) ]]; then
  # ROCm takes only the weight page release (on by default for GPU weights); RVQ BLAS was measured on CUDA.
  git -C "$source" apply "$tool_dir/qwen_tts_cuda_rvq_and_weight_pages.patch"
  if [[ $backend == cuda ]]; then
    flags+=(-DMM_QWEN_RVQ_BLAS=ON)
  fi
  # A new reference's codebook search on several threads (same codes): it holds up every request being spoken.
  git -C "$source" apply "$tool_dir/qwen_tts_rvq_threads.patch"
fi
if [[ $backend == cuda || $backend == rocm || $backend == metal ]]; then
  # Talker KV cache grows from 256 positions instead of reserving 4,096 (448 MiB); opt-in encoder release.
  git -C "$source" apply "$tool_dir/qwen_tts_kv_grow.patch"
  git -C "$source" apply "$tool_dir/qwen_tts_release_encoders.patch"
  if [[ $backend != metal ]]; then
    # One request takes the memory of one, however large max_batch is: caches and codec lanes grow when another joins, a
    # request without room on the card waits, and 5 s after the last one the extra memory goes back.
    git -C "$source" apply "$tool_dir/qwen_tts_kv_sets.patch"
    # A request alone keeps its decode graphs, so it is still spoken after another program has filled the card.
    git -C "$source" apply "$tool_dir/qwen_tts_codec_one_lane.patch"
    # A new reference waits until the answers being streamed are ahead of playback, so encoding it stalls none of them.
    git -C "$source" apply "$tool_dir/qwen_tts_ref_wait.patch"
    # A batch keeps one buffer for its step graphs, taken when a request joins. On a card another program fills, the newest
    # requests wait in host memory instead of being cut off, and a request that cannot join waits.
    git -C "$source" apply "$tool_dir/qwen_tts_batch_memory.patch"
    # The clean-up also frees recorded CUDA and HIP graphs. The shared ggml of Linux CUDA has the same two functions
    # (ggml_cuda_trim.patch).
    if [[ $backend == rocm ]]; then git -C "$source/ggml" apply "$tool_dir/qwen_tts_ggml_cuda_trim.patch"; fi
  fi
fi
if [[ $backend == cuda ]]; then
  # Opt-in, off by default: MM_QWEN_TTS_CODEC_F32=1 keeps the F32 pack's codec conv kernels F32 (F32 direct conv_2d,
  # F32 depthwise im2col) instead of loading them as F16, for FP32-matched comparisons against F32 peers.
  git -C "$source" apply "$tool_dir/qwen_tts_codec_f32.patch"
  # Those F32 kernels take the shared ggml's F32 implicit GEMM (F32 FMA, no tensor cores).
  git -C "$source" apply "$tool_dir/qwen_tts_shared_ggml.patch"
  # A request alone keeps the talker hidden states in a one column buffer of its own: in the wide one it was 6 % slower on
  # an RTX 5090. (ROCm showed no such loss and keeps one column per seat.)
  git -C "$source" apply "$tool_dir/qwen_tts_bridge_grow.patch"
fi
if [[ $backend == rocm ]]; then
  # A graph the GPU could not run (out of memory) fails its own request, and the next one runs. (The shared ggml of
  # Linux CUDA has these patches already.)
  git -C "$source/ggml" apply "$tool_dir"/ggml_cuda_report_failure{,_chunks,_cublas}.patch
  # Batched matmuls without the pointer-array GEMM, which allocates host memory on every call.
  git -C "$source/ggml" apply "$tool_dir/ggml_hip_broadcast_mul_mat.patch"
fi
if [[ $backend == rocm ]]; then
  # Buffered ICL decode: reference frames skip the upsample + DAC stack beyond its 12-frame receptive field.
  git -C "$source" apply "$tool_dir/qwen_tts_codec_context_trim.patch"
fi
if [[ $backend == cpu && $host_os == Linux && $(uname -m) == x86_64 ]]; then
  # x86 CPU: the ICL reference only feeds the codec conv stack its 12-frame receptive field and the talker attention
  # window grows in 64-step spans (both byte-identical); llamafile SGEMM takes the n >= 2 matmuls (prefill, codec).
  # The trim goes before codec_cancel (both edit codec_chunked_decode); the DAC crop stays Android-only (x86 timed without it).
  git -C "$source" apply "$tool_dir/qwen_tts_codec_context_trim.patch"
  git -C "$source" apply "$tool_dir/qwen_tts_cpu_kv_window.patch"
  # Thread count env, codec-decode cancel, overlapped codec decode, load-time code predictor requant, ABI 7 options for them.
  for patch in cpu_threads codec_cancel codec_async cp_quant cpu_init_options; do
    git -C "$source" apply "$tool_dir/qwen_tts_$patch.patch"
  done
  flags+=(-DGGML_LLAMAFILE=ON)
fi
if [[ $backend == cpu && $host_os == Linux ]]; then
  # Linux CPU memory (byte-identical): the talker KV cache starts as kernel zero pages instead of a 896 MiB memset and
  # batch slot compaction copies only used positions; checkpoint pages are released after every load-time copy.
  git -C "$source" apply "$tool_dir/qwen_tts_cpu_lazy_kv.patch"
  git -C "$source" apply "$tool_dir/qwen_tts_cpu_release_copied_pages.patch"
fi
if [[ $backend == android ]]; then
  # Android CPU memory (byte-identical): weights stay in the read-only GGUF mapping (MM_QWEN_TTS_MAPPED_WEIGHTS=0
  # copies), pages of tensors still copied at load are released, and the talker KV cache grows from 256 positions
  # instead of a 896 MiB memset (lazy zero pages cost the talker 20-27 % per step on phones with THP=always).
  git -C "$source" apply "$tool_dir/qwen_tts_cpu_mapped_weights.patch"
  git -C "$source" apply "$tool_dir/qwen_tts_cpu_release_copied_pages.patch"
  git -C "$source" apply "$tool_dir/qwen_tts_kv_grow.patch"
  # 64-step attention window (opt-qwen3-tts-0/6's qwen_tts_cpu_kv_window.patch rebased on the growing cache).
  git -C "$source" apply "$tool_dir/qwen_tts_kv_window_on_grow.patch"
  git -C "$source" apply "$tool_dir/qwen_tts_android_mapped_default.patch"
  # Talker and code-predictor matmul weights re-laid out at load for ggml's dotprod/i8mm GEMV kernels
  # (CPU_REPACK; MM_QWEN_TTS_REPACK=0 keeps the plain layout; no-op on builds without ARM dotprod).
  git -C "$source" apply "$tool_dir/qwen_tts_cpu_repack.patch"
fi
if [[ $backend == android ]]; then
  # The ICL reference only feeds the codec conv stack its 12-frame receptive field, and each DAC stage drops the
  # leading samples no later stage reads (both byte-identical).
  git -C "$source" apply "$tool_dir/qwen_tts_codec_context_trim.patch"
  git -C "$source" apply "$tool_dir/qwen_tts_codec_dac_crop.patch"
fi
if [[ $backend == android ]]; then
  # Opt-in, off by default: MM_QWEN_TTS_CPU_THREADS, and MM_QWEN_TTS_CODEC_THREADS=N decodes each finished chunk of
  # MM_QWEN_TTS_CODEC_CHUNK frames on its own N-thread pool while the talker keeps generating (opt-qwen3-tts-2's
  # overlapped decode; output = the streamed output).
  git -C "$source" apply "$tool_dir/qwen_tts_cpu_threads.patch"
  git -C "$source" apply "$tool_dir/qwen_tts_codec_async.patch"
  git -C "$source" apply "$tool_dir/qwen_tts_codec_async_chunk.patch"
fi
if [[ $backend == cpu && $host_os == Darwin && $(uname -m) == arm64 ]]; then
  # Apple CPU: the ICL reference only feeds the codec conv stack its 12-frame receptive field and the talker attention
  # window grows in 64-step spans (both byte-identical); llamafile SGEMM takes the n >= 2 matmuls (prefill, codec).
  git -C "$source" apply "$tool_dir/qwen_tts_codec_context_trim.patch"
  git -C "$source" apply "$tool_dir/qwen_tts_cpu_kv_window.patch"
  # MM_QWEN_TTS_CODEC_THREADS override for the buffered codec decode (Apple default: half the talker threads).
  git -C "$source" apply "$tool_dir/qwen_tts_cpu_codec_threads.patch"
  flags+=(-DGGML_LLAMAFILE=ON)
  # Codec conv1d (K accumulated SGEMMs over strided input views) and large F32 matmuls run on
  # Accelerate's matrix unit (AMX/SME), 1.5-4x the NEON tiles on the DAC shapes.
  git -C "$source/ggml" apply "$tool_dir/qwen_tts_ggml_cpu_accelerate.patch"
fi
if [[ $host_os == Darwin && $backend != android ]]; then
  printf '_qt_*\n' >"$source/qwen-exports.txt"
  flags+=("-DCMAKE_SHARED_LINKER_FLAGS=-Wl,-exported_symbols_list,$source/qwen-exports.txt")
else
  flags+=(-DCMAKE_SHARED_LINKER_FLAGS=-Wl,--exclude-libs,ALL)
fi
cmake -S "$source" -B "$source/build" -G Ninja -DCMAKE_BUILD_TYPE=Release "${flags[@]}"
cmake --build "$source/build" --target qwen --parallel "${CMAKE_BUILD_PARALLEL_LEVEL:-4}"
licenses="$prefix/share/licenses/qwen-native"
mkdir -p "$prefix/include" "$prefix/lib" "$licenses"
cp "$source/src/qwen.h" "$prefix/include/"
cp "$source/LICENSE" "$licenses/LICENSE.qwentts"
find "$source/build" \( -name libqwen.so -o -name libqwen.dylib \) -exec cp -P {} "$prefix/lib/" \;
[[ -f "$prefix/lib/libqwen.so" || -f "$prefix/lib/libqwen.dylib" ]]
printf 'qwentts.cpp %s\n' "$revision" >"$licenses/revisions.txt"
# The shared ggml of Linux CUDA brings its own license and is not at the submodule's revision.
if [[ $backend != cuda ]]; then
  cp "$source/ggml/LICENSE" "$licenses/LICENSE.ggml"
  printf 'ggml %s\n' "$ggml_revision" >>"$licenses/revisions.txt"
fi
