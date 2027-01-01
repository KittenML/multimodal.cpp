#!/usr/bin/env bash
# Builds the pinned audio.cpp C API (include/audiocpp.h + lib/libaudiocpp) that the ggml_tts plugin links
# (-DMM_GGML_TTS_SDK=PREFIX). The deployed SDK patches are applied by default.
set -euo pipefail

destination=${1:?usage: build_ggml_tts_sdk.sh PREFIX cpu|cuda|rocm|metal|android [GPU_ARCH] [patched|stock|test] [MODELS] [SHARED_GGML]}
backend=${2:?select a backend}
arch=${3:-}
variant=${4:-patched}
models=${5:-chatterbox_turbo}
# A ggml SDK prefix (the release package's shared build): audio.cpp links it instead of its own copy. Linux CUDA only.
shared_ggml=${6:-}
tool_dir=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
# Order matters: sdk-turbo-metal.patch edits code that sdk-apple-cpu-chatterbox.patch adds, and sdk-turbo-clone.patch
# (Chatterbox Turbo voice cloning) edits both, and sdk-turbo-metal-prefix.patch edits code that it adds.
# sdk-streaming.patch adds the audio callback that a runner built with MM_GGML_TTS_STREAMING=ON calls.
# sdk-breeze-stream-stateful.patch: a streamed BreezeTTS chunk decodes only its new frames.
patches=("$tool_dir/../models/ggml_tts/sdk-apple-cpu-sgemm.patch" "$tool_dir/../models/ggml_tts/sdk-apple-cpu-chatterbox.patch"
         "$tool_dir/../models/ggml_tts/sdk-turbo-metal.patch" "$tool_dir/../models/ggml_tts/sdk-turbo-clone.patch"
         "$tool_dir/../models/ggml_tts/sdk-turbo-metal-prefix.patch" "$tool_dir/../models/ggml_tts/sdk-streaming.patch"
         "$tool_dir/../models/ggml_tts/sdk-breeze-stream-stateful.patch")
flags=(-DAUDIOCPP_BUILD_C_API=ON -DAUDIOCPP_MODEL_SET=custom "-DAUDIOCPP_MODELS=$models"
       -DAUDIOCPP_BUILD_NATIVE_MODEL_MANAGER=OFF -DAUDIOCPP_BUILD_SERVER_FRONTENDS=OFF
       -DENGINE_BUILD_TESTS=OFF -DENGINE_BUILD_EXAMPLES=OFF -DBUILD_SHARED_LIBS=OFF
       -DENGINE_ENABLE_CUDA=OFF -DENGINE_ENABLE_HIP=OFF -DENGINE_ENABLE_VULKAN=OFF)
# OmniVoice: short sentences without a voice need at least 2.5 s of audio tokens, or they often come out as noise.
if [[ ";$models;" == *";omnivoice;"* ]]; then
  # duration_sec and speed set the pace of long text once, not once more for every chunk after the first.
  patches+=("$tool_dir/../models/ggml_tts/sdk-omnivoice-long-text-length.patch")
  patches+=("$tool_dir/../models/ggml_tts/sdk-omnivoice-short-text.patch")
  # OmniVoice drew its position noise in an order that followed the thread count, so a seed's audio did too.
  patches+=("$tool_dir/../models/ggml_tts/sdk-omnivoice-thread-order.patch")
  # One CFG layout per request under flash attention, batched requests, reference encoders loaded on first use (GPU),
  # and an error, not a crash, for an answer too long to decode or too large to allocate.
  patches+=("$tool_dir/../models/ggml_tts/sdk-omnivoice-speed.patch")
  # x86-64 CPUs with AVX-512 VNNI: the q8_0 linears run a VNNI matmul over weights rearranged in place at load, and
  # attention defaults to flash attention.
  patches+=("$tool_dir/../models/ggml_tts/sdk-omnivoice-q8-vnni.patch")
fi
# Drama 3: about a sentence per generation and a limit on runs of known silent frames, so long text loses fewer
# sentences.
if [[ ";$models;" == *";fish_drama3;"* ]]; then
  patches+=("$tool_dir/../models/ggml_tts/sdk-drama-long-text.patch")
fi
# KittenTTS 2: an expression tag anywhere in a request conditions every chunk of it, as in the KittenTTS package.
if [[ ";$models;" == *";kitten_tts2;"* ]]; then
  patches+=("$tool_dir/../models/ggml_tts/sdk-kitten2-expression.patch")
fi
# Kokoro: "2.5" and "1,000,000" reach eSpeak whole, as in our own front end.
if [[ ";$models;" == *";kokoro_tts;"* ]]; then
  patches+=("$tool_dir/../models/ggml_tts/sdk-kokoro-numbers.patch")
fi
# KittenTTS 2 (its decoder is also BreezeTTS 2's): a request attends over the steps it needs. Before, a longer request
# left a larger cache, and a seed's audio followed the size of the cache.
patches+=("$tool_dir/../models/ggml_tts/sdk-cache-steps.patch")
# A load read a GGUF's embedded files (voices, dictionaries) many times, on macOS one character at a time and on Windows
# 4 KB at a time.
patches+=("$tool_dir/../models/ggml_tts/sdk-read-files-in-blocks.patch"
          "$tool_dir/../models/ggml_tts/sdk-read-gguf-header-once.patch")
case "$backend" in
  cpu)
    flags+=(-DAUDIOCPP_DEPLOYMENT_BUILD=ON)
    # Multi-threads the f32 repeat, conv_transpose_1d and im2col prep that ran on one thread (PCM unchanged).
    patches+=("$tool_dir/../models/ggml_tts/sdk-cpu-kernels.patch")
    # The same seed gave different audio with another thread count: attention split its keys once per thread.
    patches+=("$tool_dir/../models/ggml_tts/sdk-cpu-attention-chunks.patch")
    ;;
  cuda)
    flags+=(-DAUDIOCPP_DEPLOYMENT_BUILD=ON -DENGINE_ENABLE_CUDA=ON -DENGINE_ENABLE_CUDA_GRAPHS=ON)
    patches+=("$tool_dir/../models/ggml_tts/sdk-breeze-cuda-shared-weights.patch")
    # BreezeTTS: opt-in BF16 KV cache on CUDA (MM_BREEZE_CUDA_BF16_KV=1), as in the publisher reference.
    patches+=("$tool_dir/../models/ggml_tts/sdk-breeze-cuda-bf16-kv.patch")
    # BreezeTTS: slice the depth graph and prefetch sampling noise, so the GPU waits less for the host.
    if [[ ";$models;" == *";breeze_tts;"* ]]; then
      patches+=("$tool_dir/../models/ggml_tts/sdk-breeze-cuda-host-stalls.patch")
    fi
    if [[ -n "$arch" ]]; then flags+=("-DCMAKE_CUDA_ARCHITECTURES=$arch"); fi
    ;;
  rocm)
    rocm=${ROCM_PATH:-/opt/rocm}
    flags+=(-DAUDIOCPP_DEPLOYMENT_BUILD=ON -DENGINE_ENABLE_HIP=ON "-DCMAKE_HIP_COMPILER_ROCM_ROOT=$rocm")
    if [[ -n "$arch" ]]; then flags+=("-DCMAKE_HIP_ARCHITECTURES=$arch"); fi
    ;;
  metal)
    flags+=(-DENGINE_ENABLE_METAL=ON -DGGML_METAL_EMBED_LIBRARY=ON -DENGINE_ENABLE_OPENMP=OFF
            -DGGML_ACCELERATE=ON -DGGML_BLAS=ON -DGGML_BLAS_VENDOR=Apple)
    # Kokoro: one Metal kernel per AdaIN+activation and per LSTM direction, instead of a chain of ggml ops.
    if [[ ";$models;" == *";kokoro_tts;"* ]]; then
      patches+=("$tool_dir/../models/ggml_tts/sdk-kokoro-metal-fusion.patch")
    fi
    patches+=("$tool_dir/../models/ggml_tts/sdk-cpu-attention-chunks.patch")  # --device cpu runs ggml-cpu here too
    ;;
  android)
    ndk=${ANDROID_NDK:?set ANDROID_NDK}
    patches+=("$tool_dir/../models/ggml_tts/sdk-cpu-attention-chunks.patch")
    flags+=(-DAUDIOCPP_DEPLOYMENT_BUILD=ON "-DCMAKE_TOOLCHAIN_FILE=$ndk/build/cmake/android.toolchain.cmake"
            -DANDROID_ABI=arm64-v8a -DANDROID_PLATFORM=android-29 -DANDROID_STL=c++_shared
            -DANDROID_SUPPORT_FLEXIBLE_PAGE_SIZES=ON -DCMAKE_SHARED_LINKER_FLAGS=-Wl,-z,max-page-size=16384
            -DENGINE_ENABLE_NATIVE_CPU=OFF -DENGINE_ENABLE_OPENMP=OFF -DGGML_CPU_ARM_ARCH=armv8.2-a+dotprod+fp16)
    ;;
  *) printf 'unsupported GGML TTS backend %s\n' "$backend" >&2; exit 2 ;;
esac
# Set by the Linux ARM64 package recipe: with the build machine's SVE or i8mm, libaudiocpp stops on a Raspberry Pi 5.
if [[ -n ${MM_GGML_TTS_ARM_ARCH:-} ]]; then
  flags+=(-DENGINE_ENABLE_NATIVE_CPU=OFF "-DGGML_CPU_ARM_ARCH=$MM_GGML_TTS_ARM_ARCH")
fi

if [[ -n $shared_ggml ]]; then
  [[ $backend == cuda ]] || { echo "a shared ggml is supported for cuda only" >&2; exit 2; }
  flags+=("-DAUDIOCPP_GGML_SOURCE_DIR=$tool_dir/../models/ggml_tts/shared_ggml" "-DCMAKE_PREFIX_PATH=$shared_ggml")
fi

# The patched tests of Drama 3's chunking and pause limit, and of attention across thread counts and cache sizes, run in
# the x86-64 Linux CPU build.
run_tests=
if [[ $variant == patched && $backend == cpu && ";$models;" == *";fish_drama3;"* && $(uname -sm) == "Linux x86_64" ]]; then
  run_tests=1
  flags+=(-DENGINE_BUILD_TESTS=ON)
fi

mkdir -p "$destination/lib" "$destination/include"
prefix=$(cd "$destination" && pwd)
revision=b913f2e4cfc731eb97712af5545d80f3dbd68cad
source=${GGML_TTS_SDK_SOURCE:-$(mktemp -d)}
mkdir -p "$source"
git -C "$source" init -q
# Submodule URLs are relative to origin.
git -C "$source" remote add origin https://github.com/0xShug0/audio.cpp.git
git -C "$source" -c http.version=HTTP/1.1 fetch --depth=1 origin "$revision"
git -C "$source" checkout -q --detach FETCH_HEAD
git -C "$source" submodule update --init --recursive --depth=1
ggml_openmp=ON
if [[ $variant != stock ]]; then
  for patch in "${patches[@]}"; do git -C "$source" apply "$patch"; done
  if [[ $backend == cpu || $backend == android || $backend == metal ]]; then
    # BF16 matmuls on 64-bit Arm; no effect on other CPUs. --ignore-whitespace: this ggml copy has CRLF line endings.
    git -C "$source" apply --ignore-whitespace --whitespace=nowarn --directory=external/ggml \
      "$tool_dir/ggml_arm_bf16_runtime.patch"
  fi
  if [[ $backend == metal ]]; then
    # Compile the Metal kernels a graph uses, not all of them at a first start. Made for the ggml of edge-dit, which has
    # the same code around it with LF line ends.
    git -C "$source" apply --ignore-whitespace --whitespace=nowarn -C1 --directory=external/ggml \
      "$tool_dir/ggml_metal_on_demand_single.patch"
    # A graph the GPU could not run (out of memory) fails its own request, and the next one runs.
    git -C "$source" apply --ignore-whitespace --whitespace=nowarn -C2 --directory=external/ggml \
      "$tool_dir/ggml_metal_report_failure.patch"
  fi
  # ggml's own threads instead of libgomp's: beside busy programs a waiting one sleeps. libgomp's looked or slept at
  # every operation, and breeze and Chatterbox cloning took over ten times as long. audio.cpp's own loops keep OpenMP.
  if [[ $backend == cpu && $(uname -sm) == "Linux x86_64" ]]; then
    ggml_openmp=OFF
    git -C "$source" apply --ignore-whitespace --whitespace=nowarn --directory=external/ggml \
      "$tool_dir/ggml_cpu_barrier_sleep.patch"
  fi
  # The shared ggml has this patch already.
  if [[ ($backend == cuda || $backend == rocm) && -z $shared_ggml ]]; then
    # A graph the GPU could not run (out of memory) fails its own request, and the next one runs.
    git -C "$source" apply --ignore-whitespace --whitespace=nowarn --directory=external/ggml \
      "$tool_dir/ggml_cuda_report_failure.patch"
  fi
  if [[ $backend == cuda ]]; then
    # Flash attention adds V*softmax in FP16: 13% off at 32k keys (long generations) without this.
    git -C "$source" apply --ignore-whitespace --whitespace=nowarn --directory=external/ggml \
      "$tool_dir/audiocpp_ggml_cuda_flash_f32_sums.patch"
  fi
fi
# "test" (PR CI, cpu, models "omnivoice;fish_drama3;kitten_tts2"): only the tests that a seed's audio does not follow
# the thread count or an earlier request, and which texts of KittenTTS 2 are expressive. They need the patched ggml and a
# few files, not the engine.
if [[ $variant == test ]]; then
  cmake -S "$source/external/ggml" -B "$source/build-ggml" -G Ninja -DCMAKE_BUILD_TYPE=Release -DBUILD_SHARED_LIBS=OFF \
    -DGGML_NATIVE=OFF -DGGML_BUILD_TESTS=OFF -DGGML_BUILD_EXAMPLES=OFF "-DGGML_OPENMP=$ggml_openmp"
  cmake --build "$source/build-ggml" --parallel "${CMAKE_BUILD_PARALLEL_LEVEL:-8}"
  framework=("$source"/src/framework/{core/{backend,execution_context,host_memory,module},debug/trace,io/{filesystem,json}}.cpp
             "$source"/src/framework/modules/{activation_modules,linear_module,lookup_modules,norm_modules}.cpp
             "$source"/src/framework/modules/{positional_modules,primitive_modules,structural_modules}.cpp
             "$source"/src/framework/modules/{optimizations/fast_kv_modules,transformers/{causal_decoder,causal_decoder_runtime,decoder}}.cpp
             "$source"/{src/framework/runtime/kv_cache.cpp,external/cJSON/cJSON.c})
  for name in cpu_attention_threads omnivoice_noise_order omnivoice_q8_linear kitten_tts2_expression causal_decoder_cache_steps; do
    files=("$source/tests/unittests/test_$name.cpp")
    [[ $name != causal_decoder_cache_steps ]] || files+=("${framework[@]}")
    g++ -O2 -std=c++17 -I"$source/include" -I"$source/external/ggml/include" -I"$source/external/cJSON" "${files[@]}" \
      "$source"/build-ggml/src/{libggml.a,libggml-cpu.a,libggml-base.a} -fopenmp -lpthread -ldl -o "$source/build-ggml/$name"
    "$source/build-ggml/$name"
  done
  if [[ $(uname -sm) == "Linux x86_64" ]]; then  # waiting threads give their CPUs up beside busy programs
    g++ -O2 -std=c++17 -I"$source/external/ggml/include" "$tool_dir/../tests/ggml_cpu_threads_test.cc" \
      "$source"/build-ggml/src/{libggml.a,libggml-cpu.a,libggml-base.a} -fopenmp -lpthread -ldl -o "$source/build-ggml/threads"
    MM_REQUIRE_GGML_THREADS=1 "$source/build-ggml/threads"
  fi
  exit 0
fi
cmake -S "$source" -B "$source/build" -G Ninja -DCMAKE_BUILD_TYPE=Release "-DGGML_OPENMP=$ggml_openmp" "${flags[@]}"
cmake --build "$source/build" --target audiocpp --parallel "${CMAKE_BUILD_PARALLEL_LEVEL:-8}"
if [[ -n $run_tests ]]; then
  cmake --build "$source/build" --parallel "${CMAKE_BUILD_PARALLEL_LEVEL:-8}" --target \
    text_chunking_test fish_drama3_sampler_test cpu_attention_threads_test causal_decoder_cache_steps_test
  ctest --test-dir "$source/build" -R '^(text_chunking|fish_drama3_sampler|cpu_attention_threads|causal_decoder_cache_steps)_test$' \
    --no-tests=error --output-on-failure
fi
if [[ $backend != android ]]; then
  # The GGUF writer tools/get_model.py --precision runs on the publisher checkpoints of Chatterbox Turbo and BreezeTTS 2.
  cmake --build "$source/build" --target audiocpp_gguf --parallel "${CMAKE_BUILD_PARALLEL_LEVEL:-8}"
  mkdir -p "$prefix/bin" "$prefix/share/model_specs"
  cp "$source/build/bin/audiocpp_gguf" "$prefix/bin/"
  cp "$source"/model_specs/{chatterbox_turbo,breeze_tts,qwen3_tts}.json "$prefix/share/model_specs/"
fi
cp -a "$source"/build/bin/libaudiocpp* "$prefix/lib/"
cp "$source/include/audiocpp.h" "$prefix/include/"
# The libraries linked into libaudiocpp besides ggml, with their notices.
notices="$prefix/share/licenses/audio.cpp"
for file in cJSON/LICENSE libyaml/License utf8proc/LICENSE.md sentencepiece/LICENSE \
    sentencepiece/third_party/{absl,darts_clone,esaxx,protobuf-lite}/LICENSE; do
  mkdir -p "$notices/${file%/*}"
  cp "$source/external/$file" "$notices/$file"
done
# external/llama_tokenizer is code from llama.cpp: MIT, with the copyright line of ggml's LICENSE.
mkdir -p "$notices/llama_tokenizer"
cp "$source/external/ggml/LICENSE" "$notices/llama_tokenizer/LICENSE"
printf 'audio.cpp %s %s %s\n' "$revision" "$variant" "$backend" >"$prefix/SOURCE"
