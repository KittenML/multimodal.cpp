#!/bin/bash
# packaging/ios/build_ios.sh ROUTE OUT : build Multimodal.cpp for iPhone (arm64, iOS 17+, GGML Metal + CPU, pure C++, static)
# plus the MMBench sample app (bench/mmbench.mm) as an ad-hoc-signed OUT/MMBench.ipa.
# packaging/ios/build_ios.sh app OUT [RUNNER...] : build OUT/MultimodalRunner.ipa, the one app that `multimodal --device iphone`
# installs. Every runner is an embedded framework (Frameworks/RUNNER.framework) holding the server, the core, its plugins and its
# engine with that engine's own ggml copy. Each framework exports only mm_runner_main, so the ggml copies never meet.
# packaging/ios/build_ios.sh framework RUNNER OUT : build one runner framework into OUT/Frameworks.
# Every MMBench route links exactly one ggml copy, so each route is its own app:
#   ggml-tts     Chatterbox Turbo, Qwen3-TTS, BreezeTTS 2 and Kokoro   (audio.cpp b913f2e + models/ggml_tts/sdk-*.patch)
#   qwen-native  Qwen3-TTS Base / CustomVoice                         (qwentts.cpp 2edb35f, patched for iOS)
#   speech       Qwen3-ASR, Parakeet TDT (speech.cpp GGUF route)       (speech.cpp d4b53e6)
#   whisper      Whisper large-v3-turbo (GGUF pack)                    (whisper.cpp d2c6f05 + tools/whisper_{mapped_weights,encoder_fa_pad,metal_cpy_contig,reuse_language_encoding,token_limit,beam_sampling,dtw_per_call}.patch)
#   wan         Wan2.2 TI2V-5B (Metal, macOS with Xcode)
#   indic        IndicConformer 600M (GGUF pack)                       (GGML 2e032120)
#   kitten-asr   KittenASR Tiny, Small Enhanced and Medium Enhanced  (native KittenASR SDK)
# Runner frameworks use the desktop runner names (packaging/runners.json) and these routes:
#   kokoro, turbo, ggml-tts -> ggml-tts; qwen-tts -> qwen-native; gguf-asr -> speech; whisper; indic; kitten-asr;
#   cohere-asr (Cohere Transcribe 2.0 and Nano, Nemotron 3.5 ASR, AST AudioSet, Moonshine Streaming, WeSpeaker, ZONOS3,
#   Chatterbox, Pokka Mini, Nemotron 3 Diarization, pyannote Community-1 and VoxCPM2; runner on ggml 4b32604);
#   kitten2 (KittenTTS 2 ternary; runner on ggml 4b32604); tinyasr (TinyASR; runner on ggml 4b32604)
# Needs: cmake >= 3.28, ninja, git, an iPhoneOS SDK (IOS_SDK), clang (Linux: LLVM 19 + lld; macOS: Xcode), rcodesign or codesign.
# The runner frameworks also need header-only Boost >= 1.74 and nlohmann/json in their own prefixes (IOS_BOOST_INCLUDE,
# IOS_JSON_INCLUDE): never point an iPhone build at the host's /usr/include.
set -euo pipefail
route=${1:?ggml-tts|qwen-native|speech|whisper|indic|kitten-asr|wan|app|framework}
repo=$(cd "$(dirname "$0")/../.." && pwd); here=$repo/packaging/ios
ios_runners_default="kokoro whisper"
if [[ $route == app ]]; then
  out=$(mkdir -p "${2:?OUT}" && cd "$2" && pwd); shift 2
  runners=("$@"); [[ ${#runners[@]} -gt 0 ]] || read -r -a runners <<< "$ios_runners_default"
  # Each runner builds in its own work directory (its SDK, patches and ggml copy), then joins the app.
  # The app takes what is in these: clear an earlier build's, or a smaller app would carry its libraries and data.
  rm -rf "$out/Frameworks" "$out/espeak-ng-data" "$out/espeak-ng-COPYING"
  mkdir -p "$out/Frameworks"
  for runner in "${runners[@]}"; do
    # MM_IOS_REUSE=1 packages frameworks already built by `framework RUNNER OUT/work-RUNNER` (e.g. built in parallel).
    if [[ ${MM_IOS_REUSE:-0} != 1 || ! -f "$out/work-$runner/Frameworks/$runner.framework/$runner" ]]; then
      bash "$0" framework "$runner" "$out/work-$runner"
    fi
    rm -rf "$out/Frameworks/$runner.framework"
    cp -R "$out/work-$runner/Frameworks/$runner.framework" "$out/Frameworks/"
    if [ -d "$out/work-$runner/espeak-ng-data" ]; then
      rm -rf "$out/espeak-ng-data"
      cp -R "$out/work-$runner/espeak-ng-data" "$out/work-$runner/espeak-ng-COPYING" "$out/"
    fi
    for library in "$out/work-$runner/Frameworks/"*.dylib; do
      [ ! -f "$library" ] || cp "$library" "$out/Frameworks/"
    done
    [ ! -f "$out/work-$runner/espeak-ng-COPYING" ] || cp "$out/work-$runner/espeak-ng-COPYING" "$out/"
  done
  exec bash "$here/runner/package_app.sh" "$out" "${runners[@]}"
fi
framework=
if [[ $route == framework ]]; then
  framework=${2:?RUNNER}; out=$(mkdir -p "${3:?OUT}" && cd "$3" && pwd)
  case $framework in
    kokoro|turbo|ggml-tts) route=ggml-tts ;;
    qwen-tts) route=qwen-native ;;
    gguf-asr) route=speech ;;
    whisper|indic|kitten-asr|kitten-tts|kitten2|sano|vieneu|mithi|image|cohere-asr|tinyasr) route=$framework ;;
    video) route=video ;;
    *) echo "no iPhone route for runner $framework" >&2; exit 2 ;;
  esac
  # The kokoro runner phonemizes in process: eSpeak NG is linked into its framework.
  [[ $framework != kokoro ]] || export MM_IOS_STATIC_ESPEAK=1
  # audio.cpp model set per runner, as on desktop macOS (packaging/runners.json).
  case $framework in
    kokoro) export MM_IOS_AUDIOCPP_MODELS=kokoro_tts ;;
    turbo) export MM_IOS_AUDIOCPP_MODELS=chatterbox_turbo ;;
    ggml-tts) export MM_IOS_AUDIOCPP_MODELS="omnivoice;breeze_tts;fish_drama3;kitten_tts2" ;;
  esac
  # Runners share one SDK build per route; each framework is configured on its own.
  out_sdk_stamp="$out/sdk/.$route-$framework"
else
  out=$(mkdir -p "${2:?OUT}" && cd "$2" && pwd)
fi
if [[ $route == wan ]]; then
  # The video sample links the static edge-dit SDK directly.
  : "${IOS_SDK:=$(xcrun --sdk iphoneos --show-sdk-path)}"
  IOS_SDK="$IOS_SDK" IOS_TOOLCHAIN="$here/ios-cross.cmake" MM_EDGE_GPU=ios \
    CMAKE_BUILD_PARALLEL_LEVEL="${JOBS:-4}" bash "$repo/tools/build_edge_wan_sdk.sh" "$out/sdk"
  app="$out/Payload/MMBench.app"
  mkdir -p "$app" "$out/json/nlohmann"
  curl -fLsS --retry 3 https://raw.githubusercontent.com/nlohmann/json/v3.11.3/single_include/nlohmann/json.hpp \
    -o "$out/json/nlohmann/json.hpp"
  cxx=(xcrun --sdk iphoneos clang++ -arch arm64 -miphoneos-version-min=17.0 -isysroot "$IOS_SDK")
  "${cxx[@]}" -std=c++20 -O2 -fobjc-arc -I"$out/sdk/include" -I"$out/json" \
    -c "$here/bench/wan.mm" -o "$out/wan.o"
  "${cxx[@]}" -Wl,-dead_strip "$out/wan.o" "$out/sdk/lib/"*.a \
    -framework Foundation -framework UIKit -framework Metal -framework MetalKit \
    -framework Accelerate -framework CoreFoundation -framework IOSurface \
    -framework CoreML -framework QuartzCore -o "$app/MMBench"
  cp "$here/bench/Info.plist" "$app/"
  printf 'APPL????' > "$app/PkgInfo"
  codesign --force -s - "$app"
  codesign --verify --strict "$app"
  ditto -c -k --keepParent "$out/Payload" "$out/MMBench.ipa"
  exit
fi
: "${IOS_SDK:=/opt/ios/iPhoneOS.sdk}"; export IOS_SDK
TC="-DCMAKE_TOOLCHAIN_FILE=$here/ios-cross.cmake"
CPU=(-DGGML_NATIVE=OFF -DGGML_CPU_ARM_ARCH=armv8.6-a+dotprod+i8mm+fp16 -DGGML_OPENMP=OFF
     -DGGML_METAL=ON -DGGML_METAL_EMBED_LIBRARY=ON -DGGML_BLAS=ON -DGGML_BLAS_VENDOR=Apple
     -DGGML_ACCELERATE=ON -DGGML_BACKEND_DL=OFF)
J=${JOBS:-8}; S="$out/src"; mkdir -p "$S" "$out/sdk"
# clone URL SHA DIR [nosub]: audio.cpp vendors ggml; its only submodule (server frontends) is not needed
clone() { [ -d "$3/.git" ] || { git init -q "$3"; git -C "$3" fetch -q --depth=1 "$1" "$2"; git -C "$3" checkout -q --detach FETCH_HEAD; [ -n "${4:-}" ] || git -C "$3" submodule update -q --init --recursive --depth 1; }; }
collect() { mkdir -p "$2/lib" "$2/include"; find "$1" -name '*.a' -exec cp {} "$2/lib/" \;; }
# on_demand_kernels REPOSITORY [GGML_DIR]: compile the Metal kernels a graph uses, not all of them at every first start. The
# patch is made for ggml 4b32604; the other revisions with split kernel files differ a few lines around it (-C1).
on_demand_kernels() {
  local options=(-C1 "--directory=${2:-}" "$repo/tools/ggml_metal_on_demand.patch")
  # not a reverse check: tensor_bfloat (below) changes lines of this patch, and a re-run must still see it as applied
  grep -q 'tensor API probes took' "$1/${2:+$2/}src/ggml-metal/ggml-metal-device.m" || git -C "$1" apply "${options[@]}"
}
# tensor_bfloat REPOSITORY [GGML_DIR]: no Metal tensor API where it cannot take bfloat (the first iOS 26.0, whose tensor
# matmuls return wrong values). After on_demand_kernels, which writes the probe this changes.
tensor_bfloat() {
  grep -q 'bfloat on this OS' "$1/${2:+$2/}src/ggml-metal/ggml-metal-device.m" ||
    git -C "$1" apply -C1 "--directory=${2:-}" "$repo/tools/ggml_metal_tensor_bfloat.patch"
}
# report_failures REPOSITORY [GGML_DIR]: a Metal graph the GPU could not run (out of memory, or an app in the background)
# fails its own request, and the next one runs.
report_failures() {
  local options=(--ignore-whitespace --whitespace=nowarn -C2 "--directory=${2:-}" "$repo/tools/ggml_metal_report_failure.patch")
  git -C "$1" apply --reverse --check "${options[@]}" 2>/dev/null || git -C "$1" apply "${options[@]}"
}
# libpng PREFIX: static libpng for the media runners (image and video write PNG frames).
build_png() {
  [ ! -f "$1/lib/libpng.a" ] || return 0
  clone https://github.com/pnggroup/libpng.git v1.6.47 "$S/libpng" nosub
  cmake -S "$S/libpng" -B "$out/b-png" -G Ninja "$TC" -DCMAKE_BUILD_TYPE=Release -DPNG_SHARED=OFF -DPNG_STATIC=ON \
    -DPNG_TESTS=OFF -DPNG_TOOLS=OFF -DPNG_FRAMEWORK=OFF -DPNG_HARDWARE_OPTIMIZATIONS=ON "-DCMAKE_INSTALL_PREFIX=$1"
  cmake --build "$out/b-png" --target install --parallel "$J"
}
case $route in
ggml-tts)
  clone https://github.com/0xShug0/audio.cpp.git b913f2e4cfc731eb97712af5545d80f3dbd68cad "$S/audio" nosub
  # Explicit order (a glob in name order silently skipped patches). Breeze's Metal mapping patches and sdk-turbo-ram.patch
  # both rewrite the weight store, so one app takes one set: the default loads the BreezeTTS Q4_0 pack on iPhone;
  # MM_IOS_GGML_TTS_PATCHES="apple-cpu-sgemm apple-cpu-chatterbox turbo-metal turbo-ram streaming breeze-stream-stateful breeze-cpu-memory
  # kokoro-f16-vectors kokoro-ios kokoro-numbers" is the Chatterbox iPhone setup (weights used in place).
  git -C "$S/audio" reset -q --hard; git -C "$S/audio" clean -qfd  # stacked patches cannot be re-checked one by one, so re-runs start clean
  audio_callback=OFF
  for p in ${MM_IOS_GGML_TTS_PATCHES:-apple-cpu-sgemm apple-cpu-chatterbox turbo-metal turbo-clone streaming breeze-stream-stateful breeze-cpu-memory breeze-empty-speech-cache breeze-ios-option-cache breeze-metal-mmap breeze-ios-borrow-cpu-weights breeze-mmap-upload kokoro-f16-vectors kokoro-ios kokoro-numbers kitten2-shared-assets kitten2-expression mmap-failure-message bf16-chunked-upload breeze-ios-copy-failure read-files-in-blocks read-gguf-header-once omnivoice-long-text-length omnivoice-short-text omnivoice-thread-order drama-long-text cpu-attention-chunks cache-steps}; do
    git -C "$S/audio" apply "$repo/models/ggml_tts/sdk-$p.patch"
    if [[ $p == streaming ]]; then audio_callback=ON; fi
  done
  mkdir -p "$S/audio/include/vc"  # sdk-omnivoice-thread-order.patch includes it
  cp "$repo/core/include/vc/portable_random.h" "$S/audio/include/vc/"
  git -C "$S/audio" apply --ignore-whitespace --whitespace=nowarn -C1 --directory=external/ggml \
    "$repo/tools/ggml_metal_on_demand_single.patch"  # compile the Metal kernels a graph uses, not all of them
  # Kokoro only (its framework builds its own ggml copy): serial Metal dispatch, less peak memory on long text.
  [[ $framework != kokoro ]] || git -C "$S/audio" apply "$repo/models/ggml_tts/sdk-kokoro-ios-serial.patch"
  # BF16 matmuls on the CPU (this ggml copy has CRLF line endings).
  git -C "$S/audio" apply --ignore-whitespace --whitespace=nowarn --directory=external/ggml "$repo/tools/ggml_arm_bf16_runtime.patch"
  report_failures "$S/audio" external/ggml
  espeak_data=
  mecab_library=
  espeak_flags=("-DCMAKE_CXX_FLAGS=${CXXFLAGS:-}")
  if [[ ${MM_IOS_STATIC_ESPEAK:-0} == 1 ]]; then
    clone https://github.com/espeak-ng/espeak-ng.git 4870adfa25b1a32b4361592f1be8a40337c58d6c "$S/espeak"
    espeak_options=(-DCMAKE_BUILD_TYPE=Release -DBUILD_SHARED_LIBS=OFF -DBUILD_TESTING=OFF
      -DUSE_ASYNC=OFF -DUSE_LIBSONIC=OFF -DUSE_LIBPCAUDIO=OFF -DUSE_MBROLA=OFF
      -DUSE_SPEECHPLAYER=OFF -DESPEAK_BUILD_MANPAGES=OFF)
    cmake -S "$S/espeak" -B "$out/espeak-native" -G Ninja "${espeak_options[@]}"
    cmake --build "$out/espeak-native" --target data --parallel "$J"
    espeak_data="$out/espeak-native/espeak-ng-data"
    test -f "$espeak_data/phontab"
    cmake -S "$S/espeak" -B "$out/espeak-ios" -G Ninja "$TC" "${espeak_options[@]}" \
      -DCMAKE_MACOSX_BUNDLE=OFF "-DCMAKE_ARCHIVE_OUTPUT_DIRECTORY=$out/espeak-ios/lib" \
      '-DCMAKE_C_FLAGS=-include libkern/OSByteOrder.h -Dle16toh=OSSwapLittleToHostInt16 -Dle32toh=OSSwapLittleToHostInt32'
    cmake --build "$out/espeak-ios" --target espeak-ng --parallel "$J"
    espeak_flags=("-DCMAKE_CXX_FLAGS=${CXXFLAGS:-} -DAUDIOCPP_STATIC_ESPEAK=1 -I\"$S/espeak/src/include\"")
  fi
  if [[ ${MM_IOS_MECAB:-0} == 1 ]]; then
    if [[ $(uname -s) != Darwin ]]; then
      printf '%s\n' 'MM_IOS_MECAB requires the iPhone SDK tools from Xcode.' >&2
      exit 2
    fi
    clone https://github.com/taku910/mecab.git 61b90ba6e669dc2d7d533d4a80d206f3b31d52b1 "$S/mecab" nosub
    mkdir -p "$out/mecab-ios"
    mecab_flags="-arch arm64 -miphoneos-version-min=17.0 -isysroot $IOS_SDK -O2"
    (
      cd "$out/mecab-ios"
      printf '#include <functional>\n' | xcrun --sdk iphoneos clang++ -arch arm64 -miphoneos-version-min=17.0 \
        -isysroot "$IOS_SDK" -std=c++14 -stdlib=libc++ -x c++ -c - -o check-libcxx.o
      CC="xcrun --sdk iphoneos clang" CXX="xcrun --sdk iphoneos clang++" \
        CFLAGS="$mecab_flags" CXXFLAGS="$mecab_flags -std=c++14 -stdlib=libc++" LDFLAGS="$mecab_flags" \
        "$S/mecab/mecab/configure" --build=x86_64-apple-darwin --host=arm-apple-darwin \
        --enable-utf8-only --enable-shared --disable-static || {
          grep -E 'error:|fatal error:' config.log | tail -25 >&2 || true
          exit 1
        }
      make -C src -j "$J" libmecab.la
    )
    mecab_library="$out/mecab-ios/src/.libs/libmecab.dylib"
    test -s "$mecab_library"
  fi
  cmake -S "$S/audio" -B "$out/b-audio" -G Ninja "$TC" -DCMAKE_BUILD_TYPE=Release "${CPU[@]}" -DBUILD_SHARED_LIBS=OFF \
    -DAUDIOCPP_BUILD_C_API=ON -DAUDIOCPP_BUILD_C_API_STATIC=ON -DAUDIOCPP_MODEL_SET=custom "-DAUDIOCPP_MODELS=${MM_IOS_AUDIOCPP_MODELS:-chatterbox_turbo;qwen3_tts;breeze_tts;kokoro_tts}" \
    -DAUDIOCPP_DEPLOYMENT_BUILD=ON -DAUDIOCPP_BUILD_NATIVE_MODEL_MANAGER=OFF -DAUDIOCPP_BUILD_SERVER_FRONTENDS=OFF -DENGINE_ENABLE_METAL=ON \
    -DENGINE_ENABLE_OPENMP=OFF -DENGINE_ENABLE_NATIVE_CPU=OFF -DENGINE_BUILD_TESTS=OFF -DENGINE_BUILD_EXAMPLES=OFF \
    -DENGINE_ENABLE_CUDA=OFF -DENGINE_ENABLE_HIP=OFF -DENGINE_ENABLE_VULKAN=OFF "${espeak_flags[@]}"
  cmake --build "$out/b-audio" --target audiocpp_static --parallel "$J"
  collect "$out/b-audio" "$out/sdk/audio"
  cp "$S/audio/include/audiocpp.h" "$out/sdk/audio/include/"
  models='stub;ggml_tts'
  args=("-DMM_GGML_TTS_SDK=$out/sdk/audio" "-DMM_GGML_TTS_STREAMING=$audio_callback")
  L="$out/sdk/audio/lib"
  libs=("$L/libaudiocpp.a" "-Wl,-force_load,$L/libengine_runtime.a" "$L/libsentencepiece.a" "$L/libcjson_vendor.a" "$L/libyaml_vendor.a")
  if [[ -n $espeak_data ]]; then
    libs+=("$out/espeak-ios/lib/libespeak-ng.a" "$out/espeak-ios/lib/libucd.a")
  fi ;;
qwen-native)
  clone https://github.com/ServeurpersoCom/qwentts.cpp.git 2edb35f87b709a070b2d5379f77e5c52a1daa585 "$S/qwentts"
  # iOS starts the talker KV cache at 256 tokens and grows it as needed. Metal uses mapped weights,
  # and A19 GPUs use im2col codec convolutions. The existing environment overrides still apply.
  for p in min_new_tokens cpu_mapped_weights_ios kv_grow_ios codec_im2col reference_codec_tail sampler_draw; do
    git -C "$S/qwentts" apply -R --check "$repo/tools/qwen_tts_$p.patch" 2>/dev/null ||
      git -C "$S/qwentts" apply "$repo/tools/qwen_tts_$p.patch"
  done
  git -C "$S/qwentts/ggml" apply -R --check "$repo/tools/ggml_metal_im2col_1d.patch" 2>/dev/null ||
    git -C "$S/qwentts/ggml" apply "$repo/tools/ggml_metal_im2col_1d.patch"
  on_demand_kernels "$S/qwentts/ggml"
  tensor_bfloat "$S/qwentts/ggml"
  report_failures "$S/qwentts/ggml"
  cmake -S "$S/qwentts" -B "$out/b-qwen" -G Ninja "$TC" -DCMAKE_BUILD_TYPE=Release "${CPU[@]}" -DBUILD_SHARED_LIBS=OFF
  cmake --build "$out/b-qwen" --target qwen-core --parallel "$J"
  collect "$out/b-qwen" "$out/sdk/qwen"
  cp "$S/qwentts/src/qwen.h" "$out/sdk/qwen/include/"
  cp "$out/sdk/qwen/lib/libqwen-core.a" "$out/sdk/qwen/lib/libqwen.a"
  models='stub;qwen_native'; args=("-DMM_QWEN_NATIVE_SDK=$out/sdk/qwen"); L="$out/sdk/qwen/lib"; libs=("$L/libqwen-core.a") ;;
speech)
  clone https://github.com/nyosegawa/speech.cpp.git d4b53e6091d28e0f127e718aec06eaa433f407dd "$S/speech"
  git -C "$S/speech" apply -R --check "$repo/tools/speech_asr_bf16_sdk.patch" 2>/dev/null ||
    git -C "$S/speech" apply "$repo/tools/speech_asr_bf16_sdk.patch"
  on_demand_kernels "$S/speech/ggml"
  report_failures "$S/speech/ggml"
  cmake -S "$S/speech" -B "$out/b-speech" -G Ninja "$TC" -DCMAKE_BUILD_TYPE=Release "${CPU[@]}" -DBUILD_SHARED_LIBS=OFF
  cmake --build "$out/b-speech" --target speech-static --parallel "$J"
  collect "$out/b-speech" "$out/sdk/speech"
  cp "$S/speech/include/speech.h" "$out/sdk/speech/include/"
  cp "$out/sdk/speech/lib/libspeech-static.a" "$out/sdk/speech/lib/libspeech.a"
  models='stub;sherpa'; args=("-DMM_SPEECH_CPP_ROOT=$out/sdk/speech"); L="$out/sdk/speech/lib"
  libs=("$L/libspeech-static.a")
  for library in "$L"/lib*.a; do
    case "${library##*/}" in
      libspeech.a|libspeech-static.a|libggml*) ;;
      *) libs+=("$library") ;;
    esac
  done ;;
indic)
  clone https://github.com/ggml-org/ggml.git 2e0321200c448d94b3528ff69e432125967a8430 "$S/ggml" nosub
  on_demand_kernels "$S/ggml"
  report_failures "$S/ggml"
  cmake -S "$S/ggml" -B "$out/b-ggml" -G Ninja "$TC" -DCMAKE_BUILD_TYPE=Release "${CPU[@]}" -DBUILD_SHARED_LIBS=OFF \
    -DGGML_BUILD_TESTS=OFF -DGGML_BUILD_EXAMPLES=OFF "-DCMAKE_INSTALL_PREFIX=$out/sdk/ggml"
  cmake --build "$out/b-ggml" --target install --parallel "$J"
  models='stub;indic'; args=(-DMM_INDIC_GGML=ON -DMM_INDIC_PHONE=ON -DMM_INDIC_CPU=OFF "-DCMAKE_PREFIX_PATH=$out/sdk/ggml")
  L="$out/sdk/ggml/lib"
  # MMBench links the core archive by hand; a runner framework gets the core libraries from its own CMake build.
  if [[ -n $framework ]]; then libs=()
  else
    core_lib="$out/b-core/lib"
    libs=("$core_lib/libmm_cpu.a" "$core_lib/libmm_numerics.a" "$core_lib/libmm_platform.a")
  fi ;;
whisper)
  clone https://github.com/ggml-org/whisper.cpp.git d2c6f05a46dacf663e357bcf0ed40f542a72825d "$S/whisper"
  # weights read in place from the mmapped GGUF (plugin load option mmap, default on); encoder flash attention over keys
  # padded to 64 (masked) so Metal takes its tensor-API kernel; Metal copies into a contiguous dst skip the index
  # divisions (encoder K/V into kv_pad); with automatic language the first window reuses the encoding of the language probe;
  # a window at the token limit is decoded again only if its text repeats. Fail loudly if a patch does not apply.
  for p in whisper_mapped_weights whisper_encoder_fa_pad whisper_metal_cpy_contig whisper_reuse_language_encoding whisper_token_limit whisper_beam_sampling whisper_dtw_per_call; do
    git -C "$S/whisper" apply --reverse --check "$repo/tools/$p.patch" 2>/dev/null ||
      git -C "$S/whisper" apply "$repo/tools/$p.patch"
  done
  profile_patch="$repo/tools/whisper_ios_precision_profile.patch"
  if [[ ${MM_WHISPER_PRECISION_PROFILE:-0} == 1 ]]; then
    git -C "$S/whisper" apply --reverse --check "$profile_patch" 2>/dev/null ||
      git -C "$S/whisper" apply "$profile_patch"
  elif git -C "$S/whisper" apply --reverse --check "$profile_patch" 2>/dev/null; then
    git -C "$S/whisper" apply --reverse "$profile_patch"
  fi
  on_demand_kernels "$S/whisper" ggml
  tensor_bfloat "$S/whisper" ggml
  report_failures "$S/whisper" ggml
  cmake -S "$S/whisper" -B "$out/b-whisper" -G Ninja "$TC" -DCMAKE_BUILD_TYPE=Release "${CPU[@]}" -DBUILD_SHARED_LIBS=OFF \
    -DWHISPER_BUILD_TESTS=OFF -DWHISPER_BUILD_EXAMPLES=OFF -DWHISPER_BUILD_SERVER=OFF
  cmake --build "$out/b-whisper" --target whisper --parallel "$J"
  collect "$out/b-whisper" "$out/sdk/whisper"
  cp "$S/whisper/include/whisper.h" "$S/whisper/ggml/include/"*.h "$out/sdk/whisper/include/"
  models='stub;whisper'; args=("-DMM_WHISPER_CPP_ROOT=$out/sdk/whisper"); L="$out/sdk/whisper/lib"; libs=("$L/libwhisper.a") ;;
kitten-asr)
  sdk="$out/sdk/kitten-asr"
  IOS_TOOLCHAIN="$here/ios-cross.cmake" CMAKE_BUILD_PARALLEL_LEVEL="$J" \
    bash "$repo/tools/build_kitten_asr_sdk.sh" "$sdk" ios
  models='stub;kitten_asr'; args=("-DMM_KITTEN_ASR_ROOT=$sdk" -DCMAKE_CXX_SCAN_FOR_MODULES=OFF)
  libs=("$sdk/lib/libkasr.a") ;;
kitten-tts)
  # KittenTTS 0.8 and 2: the Kitten Inference Lite engine (models/kitten_tts/lite, built for iOS with its pthread
  # OpenMP shim).
  cmake -S "$repo/models/kitten_tts/lite" -B "$out/b-kitten" -G Ninja "$TC" -DCMAKE_BUILD_TYPE=Release \
    -DKITTEN_BUILD_C_LIBRARY=ON -DBUILD_SHARED_LIBS=OFF -DENABLE_OPENMP=OFF -DENABLE_NATIVE_ARCH=OFF -DENABLE_ARM_DOTPROD=ON \
    -DENABLE_CUDA=OFF -DKITTEN_BUILD_PYTHON_MODULE=OFF
  cmake --build "$out/b-kitten" --target kitten_tts08 --parallel "$J"
  cmake --install "$out/b-kitten" --component c_library --prefix "$out/sdk/lite"
  models='stub;kitten_tts'; args=("-DMM_KITTEN_NATIVE_ROOT=$out/sdk/lite")
  libs=() ;;
sano|vieneu|mithi)
  # Native CPU (NEON) engines in this repository.
  models="stub;$route"; libs=(); args=()
  case $route in
    sano)
      # GPL build (the weights); eSpeak NG is dlopen()ed at run time from the app's Frameworks/libespeak-ng.dylib.
      args=(-DMM_GPL=ON)
      clone https://github.com/espeak-ng/espeak-ng.git 4870adfa25b1a32b4361592f1be8a40337c58d6c "$S/espeak"
      cmake -S "$S/espeak" -B "$out/espeak-ios-shared" -G Ninja "$TC" -DCMAKE_BUILD_TYPE=Release -DBUILD_SHARED_LIBS=ON \
        -DBUILD_TESTING=OFF -DUSE_ASYNC=OFF -DUSE_LIBSONIC=OFF -DUSE_LIBPCAUDIO=OFF -DUSE_MBROLA=OFF -DUSE_SPEECHPLAYER=OFF \
        -DESPEAK_BUILD_MANPAGES=OFF -DCMAKE_MACOSX_BUNDLE=OFF -DCMAKE_MACOSX_RPATH=OFF \
        "-DCMAKE_LIBRARY_OUTPUT_DIRECTORY=$out/espeak-ios-shared/lib" \
        '-DCMAKE_C_FLAGS=-include libkern/OSByteOrder.h -Dle16toh=OSSwapLittleToHostInt16 -Dle32toh=OSSwapLittleToHostInt32'
      cmake --build "$out/espeak-ios-shared" --target espeak-ng --parallel "$J"
      espeak_dylib=$(find "$out/espeak-ios-shared" -name 'libespeak-ng*.dylib' -type f | head -1)
      test -n "$espeak_dylib" ;;
    vieneu)
      # SEA-G2P (Rust, Apache-2.0) static library for the Vietnamese text frontend, cross-built for aarch64-apple-ios.
      sea="$out/sdk/sea-g2p"
      if [ ! -f "$sea/libsea_g2p_rs.a" ]; then
        clone https://github.com/pnnbao97/sea-g2p.git e825173f235d08ea19315b2b279fb11153b44cea "$S/sea-g2p" nosub
        command -v cargo >/dev/null || . "$HOME/.cargo/env"
        rustup target add aarch64-apple-ios >/dev/null
        grep -q staticlib "$S/sea-g2p/Cargo.toml" ||
          perl -pi -e 's/crate-type = \["cdylib", "rlib"\]/crate-type = ["cdylib", "rlib", "staticlib"]/' "$S/sea-g2p/Cargo.toml"
        (cd "$S/sea-g2p" && CC_aarch64_apple_ios="clang${IOS_LLVM_SUFFIX:--19}" \
          CFLAGS_aarch64_apple_ios="--target=arm64-apple-ios17.0 -isysroot $IOS_SDK" AR_aarch64_apple_ios="llvm-ar${IOS_LLVM_SUFFIX:--19}" \
          IPHONEOS_DEPLOYMENT_TARGET=17.0 SDKROOT="$IOS_SDK" \
          cargo rustc --release --no-default-features --features capi --target aarch64-apple-ios --lib --crate-type staticlib)
        mkdir -p "$sea/include"
        cp "$S/sea-g2p/target/aarch64-apple-ios/release/libsea_g2p_rs.a" "$sea/"
        cp "$S/sea-g2p/include/sea_g2p.h" "$sea/include/"
      fi
      args=("-DMM_VIENEU_SEAG2P_DIR=$sea") ;;
    mithi)
      # The phone backend (tts08 engine + native text frontend). Its eSpeak helper is a separate process, which iOS
      # does not allow, so it is not built here.
      args=(-DMM_MITHI_PHONE=ON -DMM_MITHI_NO_CPU=ON -DMFE_BUILD_GPL_HELPER=OFF -DENABLE_OPENMP=OFF -DENABLE_NATIVE_ARCH=OFF)
      [ -d "$repo/models/mithi/phone/third_party/sources" ] || bash "$repo/models/mithi/phone/third_party/fetch.sh" ;;
  esac ;;
cohere-asr|kitten2|tinyasr)
  # Cohere Transcribe 2.0 and Nano, KittenTTS 2 ternary and TinyASR: the shared ggml revision as static iOS libraries with
  # Metal, the Arm CPU backend and Accelerate. The plugins link them through find_package(ggml).
  [[ -n $framework ]] || { echo "$route is a runner framework: use $0 app OUT $route" >&2; exit 2; }
  clone https://github.com/ggml-org/ggml.git 4b326040f9303c302abf1ab9703261be2286b167 "$S/cohere-ggml" nosub
  # The patches stack (the Metal encoder ones change lines that the earlier ones add), so a checkout takes the set once.
  # Its stamp names the set: a checkout with another set, or part of one, is refused rather than built.
  set_id=$(cat "$repo/tools"/ggml_{arm_f16_f32,arm_bf16,cpu_repack,cpu_q4_0_vnni,cpu_attention_tiles,alloc_topology,metal_q4_k_scale,metal_on_demand,metal_report_failure,metal_cpy,metal_fa_sg,metal_mul_mat_tail,metal_encoder_a19}.patch | git hash-object --stdin)
  if [[ "$(cat "$S/cohere-ggml/.mm-patches" 2>/dev/null)" != "$set_id" ]]; then
    ! grep -q GGML_TENSOR_FLAG_METAL_ENCODER "$S/cohere-ggml/include/ggml.h" ||
      { echo "$S/cohere-ggml has another set of patches: delete it and run again" >&2; exit 1; }
    for patch in ggml_arm_f16_f32 ggml_arm_bf16 ggml_cpu_repack ggml_cpu_q4_0_vnni ggml_cpu_attention_tiles ggml_alloc_topology \
        ggml_metal_q4_k_scale; do
      git -C "$S/cohere-ggml" apply --reverse --check "$repo/tools/$patch.patch" 2>/dev/null ||
        git -C "$S/cohere-ggml" apply "$repo/tools/$patch.patch"
    done
    on_demand_kernels "$S/cohere-ggml"
    report_failures "$S/cohere-ggml"
    # Metal's encoder kernels, which AST opts into on the chips they were tested on (A19 Pro here): scores in registers,
    # and adds, GELU and F16 copies written by the matmuls.
    for patch in ggml_metal_cpy ggml_metal_fa_sg ggml_metal_mul_mat_tail ggml_metal_encoder_a19; do
      git -C "$S/cohere-ggml" apply --ignore-whitespace --whitespace=nowarn "$repo/tools/$patch.patch"
    done
    echo "$set_id" > "$S/cohere-ggml/.mm-patches"
  fi
  cmake -S "$S/cohere-ggml" -B "$out/b-cohere-ggml" -G Ninja "$TC" -DCMAKE_BUILD_TYPE=Release "${CPU[@]}" \
    -DBUILD_SHARED_LIBS=OFF -DGGML_BUILD_TESTS=OFF -DGGML_BUILD_EXAMPLES=OFF "-DCMAKE_INSTALL_PREFIX=$out/sdk/cohere-ggml"
  cmake --build "$out/b-cohere-ggml" --target install --parallel "$J"
  models='stub;cohere_asr;moonshine_asr;nemotron_asr;ast_audioset;wespeaker;nemotron_diar;pyannote;zonos3;chatterbox;pokka_mini;qwen3_aligner;voxcpm2;supertonic3;smart_turn'; args=("-DCMAKE_PREFIX_PATH=$out/sdk/cohere-ggml"); libs=()
  if [[ $route == tinyasr ]]; then models='stub;tinyasr'; fi
  if [[ $route == kitten2 ]]; then
    cmake -S "$repo/models/kitten_tts/kt2n/text_deps" -B "$out/b-kt2n-text" -G Ninja "$TC" -DCMAKE_BUILD_TYPE=Release \
      "-DCMAKE_INSTALL_PREFIX=$out/sdk/kt2n-text"
    cmake --build "$out/b-kt2n-text" --target install --parallel "$J"
    models='stub;kitten_tts'
    args+=(-DMM_KITTEN_TTS_PLUGINS=kitten2 "-DKT2N_TEXT_DEPS=$out/sdk/kt2n-text" -DKT2N_AV=OFF)
  fi ;;
image)
  # Qwen Image 2.1, FLUX.3 Image Klein, MiniMax-H3-Image, Real-ESRGAN and ACE-Step (server-side GGML media backends): ggml 4b32604 with Metal,
  # libpng and ICU (tokenizer) as static iOS libraries.
  clone https://github.com/ggml-org/ggml.git 4b326040f9303c302abf1ab9703261be2286b167 "$S/media-ggml" nosub
  for patch in ggml_arm_bf16 ggml_alloc_topology ggml_metal_q4_k_scale; do
    git -C "$S/media-ggml" apply --reverse --check "$repo/tools/$patch.patch" 2>/dev/null ||
      git -C "$S/media-ggml" apply "$repo/tools/$patch.patch"
  done
  on_demand_kernels "$S/media-ggml"
  tensor_bfloat "$S/media-ggml"
  # A cancelled picture stops inside its step. Its patch changes lines next to those of report_failures: both once.
  grep -q ggml_backend_set_abort_callback "$S/media-ggml/src/ggml-metal/ggml-metal.cpp" ||
    { report_failures "$S/media-ggml"; git -C "$S/media-ggml" apply "$repo/tools/ggml_metal_abort.patch"; }
  # Real-ESRGAN's convolutions, as internal ops.
  git -C "$S/media-ggml" apply --reverse --check "$repo/tools/ggml_metal_sr_ops.patch" 2>/dev/null ||
    git -C "$S/media-ggml" apply "$repo/tools/ggml_metal_sr_ops.patch"
  # BiRefNet's sampling op.
  grep -q birefnet_sample "$S/media-ggml/src/ggml-metal/ggml-metal-device.m" ||
    git -C "$S/media-ggml" apply "$repo/tools/ggml_metal_birefnet.patch"
  # Weights larger than memory stay in the model file (models/media/paged_blocks.h).
  for patch in ggml_cpu_graph_part ggml_metal_paged_weights; do
    git -C "$S/media-ggml" apply -C1 --reverse --check "$repo/tools/$patch.patch" 2>/dev/null ||
      git -C "$S/media-ggml" apply -C1 "$repo/tools/$patch.patch"
  done
  P="$out/sdk/media"
  cmake -S "$S/media-ggml" -B "$out/b-media-ggml" -G Ninja "$TC" -DCMAKE_BUILD_TYPE=Release "${CPU[@]}" -DBUILD_SHARED_LIBS=OFF \
    -DGGML_BUILD_TESTS=OFF -DGGML_BUILD_EXAMPLES=OFF "-DCMAKE_INSTALL_PREFIX=$P"
  cmake --build "$out/b-media-ggml" --target install --parallel "$J"
  build_png "$P"
  if [ ! -f "$P/lib/libicuuc.a" ]; then
    clone https://github.com/unicode-org/icu.git release-74-2 "$S/icu" nosub
    icu_host="$out/b-icu-host"; icu_ios="$out/b-icu-ios"; mkdir -p "$icu_host" "$icu_ios"
    (cd "$icu_host" && "$S/icu/icu4c/source/configure" --disable-tests --disable-samples --disable-extras >/dev/null && make -j "$J" >/dev/null)
    cc_ios="clang${IOS_LLVM_SUFFIX:--19} --target=arm64-apple-ios17.0 -isysroot $IOS_SDK -fuse-ld=lld"
    (cd "$icu_ios" && CC="$cc_ios" CXX="${cc_ios/clang/clang++}" CFLAGS=-O2 CXXFLAGS="-O2 -std=c++17" \
      AR="llvm-ar${IOS_LLVM_SUFFIX:--19}" RANLIB="llvm-ranlib${IOS_LLVM_SUFFIX:--19}" \
      "$S/icu/icu4c/source/configure" --host=aarch64-apple-darwin --with-cross-build="$icu_host" --enable-static \
      --disable-shared --disable-tools --disable-tests --disable-samples --disable-extras --with-data-packaging=static \
      "--prefix=$P" >/dev/null && make -j "$J" >/dev/null && make install >/dev/null)
  fi
  models='stub'
  # The iPhoneOS SDK carries its own ICU headers (for the system libicucore): name this ICU's files explicitly.
  args=("-DCMAKE_PREFIX_PATH=$P" "-DICU_INCLUDE_DIR=$P/include" "-DICU_I18N_LIBRARY=$P/lib/libicui18n.a"
        "-DICU_UC_LIBRARY=$P/lib/libicuuc.a" "-DICU_DATA_LIBRARY=$P/lib/libicudata.a"
        "-DPNG_PNG_INCLUDE_DIR=$P/include" "-DPNG_LIBRARY=$P/lib/libpng.a"
        -DMM_SERVER_WITH_QWEN_IMAGE_21=ON -DMM_SERVER_WITH_FLUX_IMAGE_3=ON -DMM_SERVER_WITH_MINIMAX_H3_IMAGE=ON
        -DMM_SERVER_WITH_ACE_STEP=ON -DMM_SERVER_WITH_REAL_ESRGAN=ON)
  L="$P/lib"; libs=("$L/libicui18n.a" "$L/libicuuc.a" "$L/libicudata.a" "$L/libpng.a" -lz) ;;
video)
  # Wan2.2 TI2V-5B and LTX-2.5 (edge-dit, static iOS build with Metal) + libpng + a minimal static FFmpeg for the MP4
  # (mpeg4 video, AAC audio, mp4 muxer; the server's encoder list falls back to mpeg4 when libx264/libopenh264 are absent).
  edge="$out/sdk/edge"; P="$out/sdk/media"
  [ -f "$edge/lib/libedgedit.a" ] || IOS_TOOLCHAIN="$here/ios-cross.cmake" MM_EDGE_GPU=ios CMAKE_BUILD_PARALLEL_LEVEL="$J" \
    bash "$repo/tools/build_edge_wan_sdk.sh" "$edge"
  build_png "$P"
  if [ ! -f "$P/lib/libavformat.a" ]; then
    clone https://github.com/FFmpeg/FFmpeg.git n7.1 "$S/ffmpeg" nosub
    mkdir -p "$out/b-ffmpeg"
    ios_flags="--target=arm64-apple-ios17.0 -isysroot $IOS_SDK -miphoneos-version-min=17.0"
    (cd "$out/b-ffmpeg" && "$S/ffmpeg/configure" "--prefix=$P" --enable-cross-compile --target-os=darwin --arch=aarch64 \
      "--cc=clang${IOS_LLVM_SUFFIX:--19}" "--cxx=clang++${IOS_LLVM_SUFFIX:--19}" "--ar=llvm-ar${IOS_LLVM_SUFFIX:--19}" \
      "--ranlib=llvm-ranlib${IOS_LLVM_SUFFIX:--19}" "--nm=llvm-nm${IOS_LLVM_SUFFIX:--19}" "--strip=llvm-strip${IOS_LLVM_SUFFIX:--19}" \
      "--extra-cflags=$ios_flags" "--extra-ldflags=$ios_flags -fuse-ld=lld" --enable-static --disable-shared \
      --disable-programs --disable-doc --disable-autodetect --disable-everything --disable-avdevice --disable-avfilter \
      --disable-swresample --enable-avformat --enable-avcodec --enable-swscale --enable-encoder=mpeg4,aac \
      --enable-muxer=mp4 --enable-protocol=file >/dev/null && make -j "$J" >/dev/null && make install >/dev/null)
  fi
  export PKG_CONFIG_LIBDIR="$P/lib/pkgconfig" PKG_CONFIG_PATH=
  models='stub'
  args=("-DMM_EDGE_WAN_SDK=$edge" "-DCMAKE_PREFIX_PATH=$P" "-DPNG_PNG_INCLUDE_DIR=$P/include" "-DPNG_LIBRARY=$P/lib/libpng.a")
  libs=("$edge/lib/libedgedit.a")
  for library in "$edge/lib/"lib*.a; do
    case "${library##*/}" in libedgedit.a|libggml*) ;; *) libs+=("$library") ;; esac
  done
  libs+=("$P/lib/libavformat.a" "$P/lib/libavcodec.a" "$P/lib/libswscale.a" "$P/lib/libavutil.a" "$P/lib/libpng.a" -lz)
  L="$edge/lib" ;;
*) echo "unknown route $route"; exit 2 ;;
esac
if [[ $route != kitten-asr && $route != kitten-tts && $route != sano && $route != vieneu && $route != mithi &&
      $route != cohere-asr && $route != kitten2 && $route != tinyasr ]]; then
  libs+=("$L/libggml.a" "$L/libggml-metal.a" "$L/libggml-blas.a" "$L/libggml-cpu.a" "$L/libggml-base.a")
fi
if [[ -n $framework ]]; then
  : "${IOS_BOOST_INCLUDE:=/opt/hdr/boost/include}" "${IOS_JSON_INCLUDE:=/opt/hdr/json/include}"
  apple=(${route_apple[@]+"${route_apple[@]}"} -Wl,-framework,Foundation -Wl,-framework,Metal -Wl,-framework,MetalKit -Wl,-framework,Accelerate
         -Wl,-framework,CoreFoundation -Wl,-framework,IOSurface -Wl,-framework,QuartzCore -lc++)
  link=$(IFS=';'; printf '%s' "${libs[*]+${libs[*]};}${apple[*]}")
  fb="$out/b-fw-$framework"
  # nlohmann/json is found as a CMake package; Boost (header only) through FindBoost.
  mkdir -p "$out/json-pkg"
  printf 'add_library(nlohmann_json::nlohmann_json INTERFACE IMPORTED)\nset_target_properties(nlohmann_json::nlohmann_json PROPERTIES INTERFACE_INCLUDE_DIRECTORIES "%s")\nset(nlohmann_json_FOUND TRUE)\nset(nlohmann_json_VERSION 3.11.3)\n' \
    "$IOS_JSON_INCLUDE" > "$out/json-pkg/nlohmann_jsonConfig.cmake"
  printf 'set(PACKAGE_VERSION 3.11.3)\nset(PACKAGE_VERSION_COMPATIBLE TRUE)\n' > "$out/json-pkg/nlohmann_jsonConfigVersion.cmake"
  cmake -S "$repo" -B "$fb" -G Ninja "$TC" -DCMAKE_BUILD_TYPE=Release -DMM_BUILD_SERVER=ON -DMM_BUILD_TESTS=OFF -DMM_BUILD_CLI=OFF \
    -DMM_CPU_ISA=NEON "-DMM_MODELS=$models" "${args[@]}" -DMM_RUNNER_FRAMEWORK=ON "-DMM_RUNNER_FRAMEWORK_NAME=$framework" \
    "-DMM_RUNNER_FRAMEWORK_LIBS=$link" "-Dnlohmann_json_DIR=$out/json-pkg" "-DBoost_INCLUDE_DIR=$IOS_BOOST_INCLUDE" \
    -DBoost_NO_SYSTEM_PATHS=ON -DCMAKE_POLICY_DEFAULT_CMP0167=OLD
  cmake --build "$fb" --target multimodal-runner --parallel "$J"
  F="$out/Frameworks/$framework.framework"; rm -rf "$F"; mkdir -p "$F"
  cp "$fb/lib/$framework" "$F/$framework"
  sed -e "s/@NAME@/$framework/g" "$here/runner/Framework-Info.plist" > "$F/Info.plist"
  # Libraries the runner dlopen()s itself (sano: eSpeak NG) sit next to the frameworks in the app's Frameworks folder.
  if [[ -n ${espeak_dylib:-} ]]; then
    cp "$espeak_dylib" "$out/Frameworks/libespeak-ng.dylib"
    cp "$S/espeak/COPYING" "$out/espeak-ng-COPYING"
  fi
  if [[ ${MM_IOS_STATIC_ESPEAK:-0} == 1 && -n ${espeak_data:-} ]]; then
    rm -rf "$out/espeak-ng-data"; cp -R "$espeak_data" "$out/espeak-ng-data"; cp "$S/espeak/COPYING" "$out/espeak-ng-COPYING"
  fi
  # Only the runner entry point may be visible: a second exported symbol would let dyld bind it across runners.
  exported=$("llvm-nm${IOS_LLVM_SUFFIX:--19}" -gU "$F/$framework" 2>/dev/null || nm -gU "$F/$framework")
  if [[ $(printf '%s\n' "$exported" | awk 'NF {print $NF}') != _mm_runner_main ]]; then
    printf 'runner %s exports more than mm_runner_main:\n%s\n' "$framework" "$exported" | head -20 >&2
    exit 1
  fi
  ls -la "$F/$framework"
  exit 0
fi
cmake -S "$repo" -B "$out/b-core" -G Ninja "$TC" -DCMAKE_BUILD_TYPE=Release -DMM_BUILD_SERVER=OFF -DMM_BUILD_TESTS=OFF -DMM_BUILD_CLI=OFF \
  -DMM_CPU_ISA=NEON "-DMM_MODELS=$models" "${args[@]}"
cmake --build "$out/b-core" --target mm_core_static --parallel "$J"
# bench/sample app: C ABI only (core/include/multimodal.h); nlohmann/json for its config files
[ -f "$out/json.hpp" ] || curl -fLsS https://github.com/nlohmann/json/releases/download/v3.11.3/json.hpp -o "$out/json.hpp"
mkdir -p "$out/json/nlohmann" && cp "$out/json.hpp" "$out/json/nlohmann/json.hpp"
if [ "$(uname)" = Linux ]; then
  CXX=("clang++${IOS_LLVM_SUFFIX:--19}" --target=arm64-apple-ios17.0 -isysroot "$IOS_SDK" -fuse-ld=lld -Wl,-adhoc_codesign)
else
  CXX=(xcrun --sdk iphoneos clang++ -arch arm64 -miphoneos-version-min=17.0)
fi
A="$out/Payload/MMBench.app"; rm -rf "$out/Payload"; mkdir -p "$A"
"${CXX[@]}" -std=c++20 -O2 -fobjc-arc -x objective-c++ -DMMB_VC -I"$repo/core/include" -I"$out/json" \
  -c "$here/bench/mmbench.mm" -o "$out/mmbench.o"
"${CXX[@]}" -Wl,-dead_strip "$out/mmbench.o" "$out/b-core/lib/libmm_core_static.a" "${libs[@]}" -lc++ \
  -framework Foundation -framework UIKit -framework Metal -framework MetalKit -framework Accelerate \
  -framework CoreFoundation -framework IOSurface -framework QuartzCore -o "$A/MMBench"
cp "$here/bench/Info.plist" "$A/"; printf 'APPL????' > "$A/PkgInfo"
if [[ $route == ggml-tts && -n ${espeak_data:-} ]]; then
  cp -R "$espeak_data" "$A/espeak-ng-data"
  cp "$S/espeak/COPYING" "$A/espeak-ng-COPYING"
fi
if [[ $route == ggml-tts && -n ${mecab_library:-} ]]; then
  mkdir -p "$A/Frameworks"
  destination="$A/Frameworks/libmecab.dylib"
  cp -L "$mecab_library" "$destination"
  install_name_tool -id @rpath/libmecab.dylib "$destination"
  codesign -s - "$destination"
  cp "$S/mecab/mecab/COPYING" "$A/mecab-COPYING"
fi
if command -v rcodesign >/dev/null; then rcodesign sign "$A" >/dev/null; else codesign -s - "$A"; fi
(cd "$out" && rm -f MMBench.ipa && zip -q -r -X MMBench.ipa Payload); ls -la "$out/MMBench.ipa"
