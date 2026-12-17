# Build from source

Use CMake 3.28+ and a C++20 toolchain. Model conversion also needs Python 3.11+. For prebuilt binaries, see [Install](install.md).

## Get the source

On Ubuntu 24.04, install the build dependencies before cloning.

```sh
sudo apt-get update
sudo apt-get install -y build-essential cmake ninja-build git curl \
  libboost-dev nlohmann-json3-dev libssl-dev ffmpeg libespeak-ng1 python3
```

```sh
git clone https://github.com/KittenML/multimodal.cpp.git
cd multimodal.cpp
```

Run the remaining commands from the repository root.

## CPU

On Ubuntu 24.04, [install the build dependencies](#get-the-source), then configure and build with the CPU preset.

```sh
cmake --preset cpu
cmake --build --preset cpu --parallel 2 --target multimodal multimodal-server
```

On Apple silicon, install Xcode Command Line Tools, then build with the CPU preset.

```sh
brew install cmake ninja boost nlohmann-json ffmpeg espeak-ng python
cmake --preset cpu -DCMAKE_OSX_ARCHITECTURES=arm64 -DMM_CPU_ISA=NEON
cmake --build --preset cpu --parallel 2 --target multimodal multimodal-server
```

The CPU preset uses AVX2 on x86-64 and NEON on ARM64. For an x86-64 CPU without AVX2, configure with `-DMM_CPU_ISA=GENERIC`. Some models require AVX2 separately.

## Use a development build

Set `MULTIMODAL_RUNNER_DIR` to the directory containing your built `multimodal-server`. The CPU preset builds Kokoro.

```sh
export MULTIMODAL_RUNNER_DIR="$PWD/build/cpu/bin"
export MULTIMODAL_FFMPEG="$(command -v ffmpeg)"
build/cpu/bin/multimodal run kokoro "Hello" --device cpu -o hello.wav
```

For multiple builds, put each server and its libraries in a subdirectory named for its runner. See the [runner definitions](../packaging/runners.json) for names. The CLI uses the source tree's catalog when it runs from a build directory. Set `MULTIMODAL_CATALOG_DIR` to select a different one.

## CUDA

Install CUDA Toolkit 12.8 or later and a compatible driver. To build for one GPU, set `CMAKE_CUDA_ARCHITECTURES` to its compute capability, such as `89` for RTX 4090.

```sh
cmake --preset cuda
cmake --build --preset cuda --parallel 2 --target multimodal multimodal-server
```

## ROCm / HIP

Install ROCm 7.2.4 with rocBLAS and rocRAND under `/opt/rocm`. To build for one GPU, set `CMAKE_HIP_ARCHITECTURES` to the `gfx` target listed by `rocminfo`.

```sh
export PATH="/opt/rocm/bin:$PATH"
cmake --preset rocm
cmake --build --preset rocm --parallel 2 --target multimodal multimodal-server
```

On WSL2, follow the [ROCm driver setup](hardware/amd.md#wsl2) and run the following before building or starting the server.

```sh
export HSA_ENABLE_DXG_DETECTION=1
export LD_LIBRARY_PATH="/usr/lib/wsl/lib:/opt/rocm/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
rocminfo
```

## Metal

Build the model's dependency with its Metal option and use the CPU preset. See the [Qwen3-TTS example](#qwen3-tts).

## Windows

Install Visual Studio 2022 Build Tools with **Desktop development with C++**, Git, CMake 3.28+, and eSpeak NG. In PowerShell, run the following.

```powershell
git clone --depth 1 --branch 2026.10.16 https://github.com/microsoft/vcpkg.git build/vcpkg
.\build\vcpkg\bootstrap-vcpkg.bat -disableMetrics
.\build\vcpkg\vcpkg.exe install boost-asio boost-beast nlohmann-json --triplet x64-windows
cmake --preset windows-cpu "-DCMAKE_TOOLCHAIN_FILE=$PWD/build/vcpkg/scripts/buildsystems/vcpkg.cmake"
cmake --build --preset windows-cpu --parallel 2 --target multimodal multimodal-server
$env:MULTIMODAL_RUNNER_DIR = "$PWD\build\windows-cpu\bin\Release"
$env:Path = "$env:ProgramFiles\eSpeak NG;$env:Path"
$env:AUDIOCPP_ESPEAK_DATA = "$env:ProgramFiles\eSpeak NG\espeak-ng-data"
.\build\windows-cpu\bin\Release\multimodal.exe run kokoro "Hello" --device cpu -o hello.wav
```

For NVIDIA L4 or RTX 4090 (sm89), install CUDA Toolkit 13.0 and a compatible driver. Use the `windows-cuda` preset and build directory, and select `--device cuda:0`.

## Android and iPhone

Use the [Android](hardware/android.md) and [iPhone](hardware/iphone.md) guides for dependencies and commands.

## Model builds

MiniMax-H3 and Mithi use source setup. The other models are available through `multimodal pull`. The recipes here can also prepare files for a standalone `multimodal-server` build. Install `uv` when a recipe needs a Python environment. Set `HF_TOKEN` for gated publisher files. Launch the server using the generated `server.json` and use the request fields in the [HTTP reference](server.md).

### Kokoro, Sano, Kyutai and VieNeu

The built-in CPU models use the matching name in `MM_MODELS`. Sano needs `MM_GPL=ON`. VieNeu also needs Rust, Cargo and `libsoxr-dev`. These commands build a standalone Sano server.

```sh
cmake --preset cpu -B build/sano -DMM_MODELS='stub;sano' -DMM_GPL=ON
cmake --build build/sano --parallel 2 --target multimodal-server
python3 tools/get_model.py sano --backend cpu
build/sano/bin/multimodal-server --config packs/sano/cpu/server.json
```

For Kyutai or VieNeu, use `kyutai` or `vieneu` in place of `sano` and omit `-DMM_GPL=ON`. For a standalone Kokoro build, use `kokoro`. Add `--convert` to the Kokoro download to prepare the publisher files locally. For Japanese on Kokoro, install MeCab, add `--multilingual` to the download command, and use `packs/kokoro/cpu-multilingual/server.json`. On macOS, set `AUDIOCPP_MECAB_LIBRARY` to the Homebrew MeCab library. The Kokoro Metal build uses the GGML speech SDK with family `kokoro_tts` and model plug-in `kokoro-ggml`.

### Mithi

Install `uv` to set up Mithi's Python text frontend. On Linux x86-64, build the CPU server and prepare the model.

```sh
cmake --preset cpu -B build/mithi -DMM_MODELS='stub;mithi'
cmake --build build/mithi --parallel 2 --target multimodal-server
python3 tools/get_model.py mithi --backend cpu
build/mithi/bin/multimodal-server --config packs/mithi/cpu/server.json
```

For CUDA, use `--preset cuda` and `--backend cuda`, then load `packs/mithi/cuda/server.json`.

### Chatterbox Turbo

```sh
cmake --preset cpu -B build/turbo -DMM_MODELS='stub;turbo'
cmake --build build/turbo --parallel 2 --target multimodal-server
python3 tools/get_model.py turbo --backend cpu
build/turbo/bin/multimodal-server --config packs/turbo/cpu/server.json
```

For per-request cloning on Linux x86-64, build the clone SDK and serve its pack.

```sh
mkdir -p vendor/ort
curl -fsSL https://github.com/microsoft/onnxruntime/releases/download/v1.20.1/onnxruntime-linux-x64-1.20.1.tgz \
  | tar -xz --strip-components=1 -C vendor/ort
export LD_LIBRARY_PATH="$PWD/vendor/ort/lib:$PWD/sdk/turbo-clone/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
CMAKE_BUILD_PARALLEL_LEVEL=2 bash tools/build_turbo_clone_sdk.sh sdk/turbo-clone vendor/ort
cmake -S . -B build/turbo-clone -G Ninja -DCMAKE_BUILD_TYPE=Release -DMM_GPU=OFF \
  -DMM_MODELS='stub;turbo' -DMM_BUILD_SERVER=ON -DMM_BUILD_TESTS=OFF \
  -DMM_TURBO_CLONE_SDK="$PWD/sdk/turbo-clone"
cmake --build build/turbo-clone --parallel 2 --target multimodal-server
python3 tools/get_model.py turbo-clone --backend cpu
build/turbo-clone/bin/multimodal-server --config packs/turbo-clone/cpu/server.json
```

### KittenTTS

KittenTTS lives in `models/kitten_tts`. For the compact KittenTTS runner on Linux x86-64, build the Lite SDK from `models/kitten_tts/lite` and install ONNX Runtime.

```sh
mkdir -p build
curl -fL https://github.com/microsoft/onnxruntime/releases/download/v1.23.2/onnxruntime-linux-x64-1.23.2.tgz -o build/ort.tgz
tar -xzf build/ort.tgz -C build
ONNXRUNTIME_SDK="$PWD/build/onnxruntime-linux-x64-1.23.2"
sdk="$PWD/build/lite-sdk"
cmake -S models/kitten_tts/lite -B build/lite-sdk-build -G Ninja \
  -DCMAKE_BUILD_TYPE=Release -DKITTEN_BUILD_C_LIBRARY=ON \
  -DENABLE_OPENMP=OFF -DENABLE_NATIVE_ARCH=OFF -DENABLE_X86_AVX2=ON -DENABLE_CUDA=OFF
cmake --build build/lite-sdk-build --target kitten_tts08 --parallel 2
cmake --install build/lite-sdk-build --component c_library --prefix "$sdk"
cmake --preset cpu -B build/compact -DMM_MODELS='stub;kitten_tts' \
  -DMM_KITTEN_NATIVE_ROOT="$sdk" -DMM_KITTEN_ORT_ROOT="$ONNXRUNTIME_SDK"
cmake --build build/compact --target multimodal multimodal-server --parallel 2
model=kitten-tts-nano-0.8
build/compact/bin/multimodal pull "$model"
MULTIMODAL_RUNNER_DIR="$PWD/build/compact/bin" \
  LD_LIBRARY_PATH="$sdk/lib:$ONNXRUNTIME_SDK/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}" \
  build/compact/bin/multimodal run "$model" "Hello from Kitten." --device cpu -o hello.wav
```

For an NVIDIA GPU, install CUDA 12 with cuDNN 9, use `onnxruntime-linux-x64-gpu-1.23.2.tgz` and its directory as `ONNXRUNTIME_SDK`, and run with `--device cuda`.

`multimodal pull` downloads the ready packs for every compact model and precision. For the Q8 GGUF checkpoint, use the [GGML speech runtime](#ggml-speech-runtime) with family `kitten_tts2`.

The KittenTTS 2 GPU engine is `models/kitten_tts/kt2n`. To build it for CUDA or HIP, build its OpenFst and PCRE2 libraries, then add `-DMM_MODELS='stub;kitten_tts' -DMM_KITTEN_TTS_PLUGINS=kitten2 -DKT2N_TEXT_DEPS="$PWD/build/kt2n-text"` to the [CUDA](#cuda) or [ROCm](#rocm--hip) configure command.

```sh
tools/build_kt2n_text_deps.sh "$PWD/build/kt2n-text"
```

### Qwen3-TTS

For Linux CPU, install OpenBLAS and build the native SDK.

```sh
sudo apt-get install -y libopenblas-dev
backend=cpu
model=qwen3-tts-custom-native
sdk="$PWD/deps/qwen-native-$backend"
bash tools/build_qwen_tts_sdk.sh "$sdk" "$backend"
cmake --preset "$backend" -DMM_MODELS='stub;qwen_native' -DMM_QWEN_NATIVE_SDK="$sdk"
cmake --build --preset "$backend" --parallel 2 --target multimodal-server
python3 tools/get_model.py "$model" --backend "$backend"
LD_LIBRARY_PATH="$sdk/lib" "build/$backend/bin/multimodal-server" \
  --config "packs/$model/$backend/server.json"
```

To serve Base, set `model=qwen3-tts-base-native`. For Linux GPU builds, use the matching `cuda` or `rocm` for `backend` and supply the GPU architecture to the SDK script. For RTX 4090, pass `89` to the SDK script and add `-DCMAKE_CUDA_ARCHITECTURES=89` to the CMake configure command. The native pack accepts `--precision f32`, `bf16`, `f16`, `q8_0` or `q4_k`.

On Apple silicon, run the following for Metal.

```sh
sdk="$PWD/build/qwen-native-metal"
bash tools/build_qwen_tts_sdk.sh "$sdk" metal
cmake --preset cpu -B build/macos-qwen -DCMAKE_OSX_ARCHITECTURES=arm64 -DMM_CPU_ISA=NEON \
  -DMM_MODELS='stub;qwen_native' -DMM_QWEN_NATIVE_SDK="$sdk"
cmake --build build/macos-qwen --parallel 2 --target multimodal-server
python3 tools/get_model.py qwen3-tts-custom-native --backend metal
DYLD_LIBRARY_PATH="$sdk/lib" build/macos-qwen/bin/multimodal-server \
  --config packs/qwen3-tts-custom-native/metal/server.json
```

### GGML speech runtime

Install the [Linux build dependencies](#get-the-source). This example enables OmniVoice, BreezeTTS 2, Drama3 and KittenTTS 2 Q8 through the audio.cpp C API. The [runner definitions](../packaging/runners.json) list the families and CMake options.

```sh
sdk="$PWD/build/ggml-tts-sdk"
bash tools/build_ggml_tts_sdk.sh "$sdk" cpu "" patched 'omnivoice;breeze_tts;fish_drama3;kitten_tts2'
cmake --preset cpu -B build/ggml-tts -DMM_MODELS='stub;ggml_tts' -DMM_GGML_TTS_SDK="$sdk"
cmake --build build/ggml-tts --parallel 2 --target multimodal-server
```

For Metal, use `metal` in the SDK command and keep the CPU preset. For CUDA and ROCm, use the corresponding SDK backend, GPU architecture and Multimodal.cpp preset. Load the pack made for that backend.

### GGUF transcription runtime

For Qwen3-ASR and Parakeet on Linux x86-64, install the [build dependencies](#get-the-source), `bzip2` and `unzip`. Build with the public Speech.cpp SDK. The example below serves Qwen3-ASR. Use `parakeet` in the download command and config path to serve Parakeet.

```sh
mkdir -p build/deps
speech="$PWD/build/deps/speech-cpu"
mkdir -p "$speech/include" "$speech/lib"
curl -fL --retry 3 https://github.com/nyosegawa/speech.cpp/releases/download/v0.11.3/speech-0.11.3-linux-x64-cpu.zip -o build/deps/speech-cpu.zip
unzip -oq build/deps/speech-cpu.zip -d "$speech"
cp "$speech/speech.h" "$speech/include/"
cp -P "$speech"/libspeech.so* "$speech/lib/"
cmake --preset cpu -B build/asr-gguf -DMM_MODELS='stub;sherpa' -DMM_SPEECH_CPP_ROOT="$speech"
cmake --build build/asr-gguf --parallel 2 --target multimodal-server
```

```sh
python3 tools/get_asr_model.py qwen3-asr --backend cpu
LD_LIBRARY_PATH="$speech/lib" build/asr-gguf/bin/multimodal-server \
  --config packs/qwen3-asr/cpu/server.json
```

### Whisper

This builds the Whisper SDK and Multimodal.cpp server in Bash on Linux.

```bash
backend=cpu
whisper_gpu=
gpu_flags=()
# RTX 4090: backend=cuda; whisper_gpu=CUDA; gpu_flags=(-DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=89)
# RX 7900 XTX: backend=rocm; whisper_gpu=HIP; gpu_flags=(-DGGML_HIP=ON -DAMDGPU_TARGETS=gfx1100)
source_dir="$PWD/build/whisper-source"
sdk="$PWD/build/whisper-$backend-sdk"
git init -q "$source_dir"
git -C "$source_dir" fetch --depth 1 https://github.com/ggml-org/whisper.cpp.git d2c6f05a46dacf663e357bcf0ed40f542a72825d
git -C "$source_dir" checkout --detach FETCH_HEAD
cmake -S "$source_dir" -B "build/whisper-$backend-dep" -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DWHISPER_BUILD_TESTS=OFF -DWHISPER_BUILD_EXAMPLES=OFF -DWHISPER_BUILD_SERVER=OFF \
  -DCMAKE_INSTALL_PREFIX="$sdk" '-DCMAKE_INSTALL_RPATH=$ORIGIN' "${gpu_flags[@]}"
cmake --build "build/whisper-$backend-dep" --parallel 2
cmake --install "build/whisper-$backend-dep"
cp "$source_dir"/ggml/include/*.h "$sdk/include/"
cmake --preset cpu -B "build/whisper-$backend" -DMM_MODELS='stub;whisper' \
  -DMM_BUILD_TESTS=OFF -DMM_WHISPER_CPP_ROOT="$sdk" -DMM_WHISPER_CPP_GPU="$whisper_gpu"
cmake --build "build/whisper-$backend" --parallel 2 --target multimodal-server
python3 tools/get_model.py whisper --backend "$backend"
LD_LIBRARY_PATH="$sdk/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}" \
  "build/whisper-$backend/bin/multimodal-server" --config "packs/whisper/$backend/server.json"
```

### IndicConformer

On Linux x86-64, use the public NeMo Hindi checkpoint. For multilingual ONNX, sign in to Hugging Face, omit `--public-nemo`, and use `packs/indic/cpu/server.json`.

```sh
bash models/indic/cpu/tools/fetch_ort.sh deps
cmake --preset cpu -B build/indic -DMM_MODELS='stub;indic' -DMM_INDIC_ORT_ROOT="$PWD/deps/onnxruntime-linux-x64-1.20.1"
cmake --build build/indic --parallel 2 --target multimodal-server
python3 tools/get_model.py indic --backend cpu --public-nemo
build/indic/bin/multimodal-server --config packs/indic/cpu-nemo/server.json
```

### KittenASR

KittenASR lives in `models/kitten_asr`. Its SDK script fetches llama.cpp at a pinned commit and applies [KittenML's changes](../models/kitten_asr/kasr/llama.cpp.patch). Build it on Linux CPU.

```sh
tools/build_kitten_asr_sdk.sh "$PWD/build/kitten-asr-sdk" cpu
cmake --preset cpu -B build/kitten-asr -DMM_MODELS='stub;kitten_asr' \
  -DMM_KITTEN_ASR_ROOT="$PWD/build/kitten-asr-sdk"
cmake --build build/kitten-asr --parallel 2 --target multimodal multimodal-server
model=kitten-asr-tiny
build/kitten-asr/bin/multimodal pull "$model"
curl -fsSL https://raw.githubusercontent.com/ggml-org/whisper.cpp/d2c6f05a46dacf663e357bcf0ed40f542a72825d/samples/jfk.wav -o speech.wav
MULTIMODAL_RUNNER_DIR="$PWD/build/kitten-asr/bin" \
  build/kitten-asr/bin/multimodal run "$model" speech.wav --device cpu
```

Choose `kitten-asr-small-enhanced` or `kitten-asr-medium-enhanced` for the Enhanced checkpoints. For GPU builds, pass `cuda 89` or `rocm gfx1100` to the SDK script with the architecture for your GPU. On Apple silicon, pass `metal` to the SDK script and add `-DCMAKE_OSX_ARCHITECTURES=arm64 -DMM_CPU_ISA=NEON` to the CMake configure command.

### Cohere Transcribe

Cohere Transcribe 2.0 support, including Nano and the quantized packs, lives in `models/cohere_asr` and runs on a shared ggml build. On Linux, build ggml with every x86-64 or Arm CPU variant, then the CLI and runner. Run the model page commands in the same shell.

```sh
git init -q build/ggml-source
git -C build/ggml-source fetch --depth 1 https://github.com/ggml-org/ggml.git 4b326040f9303c302abf1ab9703261be2286b167
git -C build/ggml-source checkout --detach FETCH_HEAD
cmake -S build/ggml-source -B build/ggml-build -G Ninja -DCMAKE_BUILD_TYPE=Release -DBUILD_SHARED_LIBS=ON -DGGML_LLAMAFILE=ON \
  -DGGML_NATIVE=OFF -DGGML_CPU_ALL_VARIANTS=ON -DGGML_BACKEND_DL=ON -DGGML_BUILD_TESTS=OFF -DGGML_BUILD_EXAMPLES=OFF
cmake --build build/ggml-build --parallel 2
cmake --install build/ggml-build --prefix "$PWD/build/ggml-sdk"
cmake --preset cpu -B build/cohere -DMM_MODELS='stub;cohere_asr' -DCMAKE_PREFIX_PATH="$PWD/build/ggml-sdk"
cmake --build build/cohere --parallel 2 --target multimodal multimodal-server
export PATH="$PWD/build/cohere/bin:$PATH" MULTIMODAL_RUNNER_DIR="$PWD/build/cohere/bin"
multimodal pull cohere-transcribe-2.0
curl -fsSL https://raw.githubusercontent.com/ggml-org/whisper.cpp/d2c6f05a46dacf663e357bcf0ed40f542a72825d/samples/jfk.wav -o speech.wav
multimodal run cohere-transcribe-2.0 speech.wav
```

For an NVIDIA GPU, replace `-DGGML_NATIVE=OFF -DGGML_CPU_ALL_VARIANTS=ON -DGGML_BACKEND_DL=ON` in the ggml configure command with `-DGGML_CUDA=ON -DGGML_CUDA_GRAPHS=ON -DCMAKE_CUDA_ARCHITECTURES=89 '-DCMAKE_INSTALL_RPATH=$ORIGIN'`, using your GPU's compute capability, and configure with `--preset cuda`. For an AMD GPU, use `-DGGML_HIP=ON -DGPU_TARGETS=gfx1100 '-DCMAKE_INSTALL_RPATH=$ORIGIN'` with the `gfx` target of your GPU, and configure with `--preset rocm -DCMAKE_HIP_ARCHITECTURES=gfx1100`. On WSL2, follow the [ROCm driver setup](hardware/amd.md#wsl2) first. On Apple silicon, install the dependencies with `brew install cmake ninja boost nlohmann-json` and replace the same three options with `-DGGML_METAL=ON -DGGML_OPENMP=OFF`. On Linux Arm64, install `gcc-14` and `g++-14` and add `-DCMAKE_C_COMPILER=gcc-14 -DCMAKE_CXX_COMPILER=g++-14` to the ggml configure command, because GCC 13 rejects the `+sme` CPU variant.

On Windows x64, complete the [Windows setup](#windows) and install LLVM 22.1.8, Ninja and 7-Zip. Start Git Bash from an x64 Visual Studio developer prompt. Put LLVM 22.1.8 first on `PATH` and check `clang --version`. Use the same ggml checkout commands above. Configure ggml with Clang and LLVM OpenMP so Windows can use the BF16 kernels on CPUs that support them.

```sh
cmake -S build/ggml-source -B build/ggml-build -G Ninja -DCMAKE_BUILD_TYPE=Release -DBUILD_SHARED_LIBS=ON \
  -DCMAKE_C_COMPILER=clang -DCMAKE_CXX_COMPILER=clang++ -DGGML_OPENMP_FETCH=ON -DGGML_LLAMAFILE=ON \
  -DGGML_NATIVE=OFF -DGGML_CPU_ALL_VARIANTS=ON -DGGML_BACKEND_DL=ON -DGGML_BUILD_TESTS=OFF -DGGML_BUILD_EXAMPLES=OFF
cmake --build build/ggml-build --parallel 2
cmake --install build/ggml-build --prefix "$PWD/build/ggml-sdk"
cmake --preset windows-cohere-cpu -DCMAKE_PREFIX_PATH="$PWD/build/ggml-sdk" \
  "-DCMAKE_TOOLCHAIN_FILE=$PWD/build/vcpkg/scripts/buildsystems/vcpkg.cmake"
cmake --build --preset windows-cohere-cpu --parallel 2
cmake --install build/windows-cohere-cpu --config Release --prefix "$PWD/build/cohere-install"
export PATH="$PWD/build/cohere-install/bin:$PATH" MULTIMODAL_RUNNER_DIR="$PWD/build/cohere-install/bin"
multimodal pull cohere-transcribe-2.0
curl -fsSL https://raw.githubusercontent.com/ggml-org/whisper.cpp/d2c6f05a46dacf663e357bcf0ed40f542a72825d/samples/jfk.wav -o speech.wav
multimodal run cohere-transcribe-2.0 speech.wav
```

For Android, build the Android package on a Linux x86-64 host. It holds the `multimodal` CLI with the Cohere runner and every other Android runner. Install [rustup](https://rustup.rs) first. The build runs 3 compile jobs by default; set `CMAKE_BUILD_PARALLEL_LEVEL` to change that.

```sh
bash tools/release_linux_deps.sh
curl -fsSL --create-dirs https://dl.google.com/android/repository/android-ndk-r27c-linux.zip -o build/ndk.zip
unzip -q build/ndk.zip -d build
export ANDROID_NDK="$PWD/build/android-ndk-r27c"
rustup target add aarch64-linux-android
bash tools/package_release.sh dev android-arm64 cpu dist
```

Then, in `dist`, follow the [Android guide](hardware/android.md#install-with-adb) from its `adb push` command and run the model page commands on the phone.

To build the pack yourself, convert the publisher checkpoint with [`uv`](https://docs.astral.sh/uv/) and Python 3.11 or later. The conversion needs about 8.5 GB of free disk.

```sh
uvx --from huggingface_hub hf download CohereLabs/cohere-transcribe-2.0 \
  --revision e7a14c47621a0b2f905fe22e42f601ac0e218201 --local-dir build/cohere-checkpoint
python3 tools/convert_cohere_transcribe_gguf.py build/cohere-checkpoint cohere-transcribe-2.0-bf16.gguf
```

The converter checks the checkpoint digest and prints the SHA-256 of the 4.3 GB BF16 pack, which matches the file that `multimodal pull` downloads.

For Cohere Transcribe 2.0 Nano, download and convert the Nano checkpoint. Build `multimodal-cli` and `vc-gguf-quantize` with `cmake --build build/cohere --parallel 2 --target multimodal-cli vc-gguf-quantize`, then run Nano with `multimodal-cli --model cohere-transcribe-2.0-nano --device-kind cpu --pack cohere-transcribe-2.0-nano-bf16.gguf --audio speech.wav`.

```sh
uvx --from huggingface_hub hf download CohereLabs/cohere-transcribe-2.0-nano \
  --revision d99838e261282b5198596c33d7a106ca66230ff0 --local-dir build/cohere-nano-checkpoint
python3 tools/convert_cohere_transcribe_gguf.py --model cohere-transcribe-2.0-nano \
  build/cohere-nano-checkpoint cohere-transcribe-2.0-nano-bf16.gguf
```

To make a Q8_0 or Q4_K pack from either BF16 pack, quantize it and keep the decoder token embedding and the boundary head's `sub` table in BF16. Load a quantized pack with the model name of its BF16 source.

```sh
vc-gguf-quantize cohere-transcribe-2.0-bf16.gguf cohere-transcribe-2.0-q8_0.gguf q8_0 \
  --keep token_embedding --keep boundary_head.sub --threads 8
vc-gguf-quantize cohere-transcribe-2.0-bf16.gguf cohere-transcribe-2.0-q4_k.gguf q4_k \
  --keep token_embedding --keep boundary_head.sub --threads 8
```

## Image runtime

On Ubuntu, install `pkg-config`, `libpng-dev`, `libicu-dev`, `libopenblas-dev` and `jq`. Select CPU (default), CUDA or ROCm in Bash. Set `MM_IMAGE_BACKEND` to `cuda` or `rocm`. The GPU targets default to RTX 4090 (sm89) and RX 7900 XTX (gfx1100). For another GPU, export `CUDAARCHS` (for example `75` for T4, `86` for RTX 30 series, `90` for H100, `100` for B200, `120` for RTX 5090) or `HIPARCHS` with the `gfx` name that `rocminfo` lists (for example `gfx1201` for RX 9070 XT or `gfx942` for MI300X). Install the corresponding GPU dependencies above.

```bash
backend=${MM_IMAGE_BACKEND:-cpu}
sdk="$PWD/build/media-ggml-$backend"
sdk_flags=()
prefix=$sdk
case "$backend" in
  cpu) ;;
  cuda) sdk_flags=(-DGGML_CUDA=ON "-DCMAKE_CUDA_ARCHITECTURES=${CUDAARCHS:-89}"
    -DGGML_NATIVE=OFF -DGGML_BLAS=ON -DGGML_BLAS_VENDOR=OpenBLAS) ;;
  rocm) sdk_flags=(-DGGML_HIP=ON "-DCMAKE_HIP_ARCHITECTURES=${HIPARCHS:-gfx1100}"
    -DGGML_NATIVE=OFF -DGGML_BLAS=ON -DGGML_BLAS_VENDOR=OpenBLAS
    -DCMAKE_PREFIX_PATH=/opt/rocm -DCMAKE_HIP_COMPILER_ROCM_ROOT=/opt/rocm
    -DCMAKE_HIP_COMPILER=/opt/rocm/llvm/bin/clang++)
    prefix="$sdk;/opt/rocm" ;;
  *) echo 'Set MM_IMAGE_BACKEND to cpu, cuda, or rocm.' >&2; exit 2 ;;
esac
git init -q build/media-ggml-source
git -C build/media-ggml-source fetch --depth=1 https://github.com/ggml-org/ggml.git 4b326040f9303c302abf1ab9703261be2286b167
git -C build/media-ggml-source checkout --detach FETCH_HEAD
if [ "$backend" = rocm ]; then git -C build/media-ggml-source apply "$PWD/tools/flux_q8f16_ggml.patch"; fi
cmake -S build/media-ggml-source -B "build/media-ggml-build-$backend" -G Ninja \
  -DCMAKE_BUILD_TYPE=Release -DGGML_BUILD_TESTS=OFF -DGGML_BUILD_EXAMPLES=OFF \
  -DBUILD_SHARED_LIBS=ON -DCMAKE_INSTALL_PREFIX="$sdk" '-DCMAKE_INSTALL_RPATH=$ORIGIN' "${sdk_flags[@]}"
cmake --build "build/media-ggml-build-$backend" --parallel 2
cmake --install "build/media-ggml-build-$backend"
cmake --preset cpu -B "build/images-$backend" -DMM_MODELS=stub \
  -DCMAKE_PREFIX_PATH="$prefix" -DMM_SERVER_WITH_QWEN_IMAGE_21=ON \
  -DMM_SERVER_WITH_FLUX_IMAGE_3=ON -DMM_SERVER_WITH_MINIMAX_H3_IMAGE=ON
cmake --build "build/images-$backend" --parallel 2 --target multimodal-server
```

### MiniMax-H3-Image

After building the CPU image runtime, prepare a local copy of the weights and start the image server. Publisher access restrictions apply.

```sh
python3 tools/get_model.py minimax-h3 --backend cpu --convert
sdk="$PWD/build/media-ggml-cpu"
LD_LIBRARY_PATH="$sdk/lib:$sdk/lib64${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}" \
  build/images-cpu/bin/multimodal-server --config packs/minimax-h3/cpu/server.json
```

For FLUX or Qwen Image, use `flux` or `qwen-image-2.1` in the download command and config path. Use the same backend for the build and model files.

## Video runtime

On Ubuntu, install `pkg-config`, `libpng-dev`, `libopenblas-dev`, `libavformat-dev`, `libavcodec-dev`, `libavutil-dev`, `libswscale-dev` and `jq`. Use Bash. Select `MM_VIDEO_BACKEND=cpu` (default), `cuda` or `rocm`, and set `CUDAARCHS` or `HIPARCHS` as for the image runtime. For the CUDA LTX Q4_K build, export `MM_EDGE_LTX_COMPACT=1` first.

```bash
backend=${MM_VIDEO_BACKEND:-cpu}
case "$backend" in
  cpu) device=cpu; sdk_arch=() ;;
  cuda) device=cuda; sdk_arch=("${CUDAARCHS:-89}") ;;
  rocm) device=ROCm0; sdk_arch=("${HIPARCHS:-gfx1100}") ;;
  *) echo 'Set MM_VIDEO_BACKEND to cpu, cuda, or rocm.' >&2; exit 2 ;;
esac
sdk="$PWD/build/edge-wan-$backend"
MM_EDGE_GPU="$backend" CMAKE_BUILD_PARALLEL_LEVEL=2 \
  bash tools/build_edge_wan_sdk.sh "$sdk" "${sdk_arch[@]}"
cmake --preset cpu -B "build/video-$backend" -DMM_MODELS=stub -DMM_EDGE_WAN_SDK="$sdk"
cmake --build "build/video-$backend" --parallel 2 --target multimodal-server
```

To serve Wan on CPU, run these commands after building the CPU video runtime. Use `ltx` instead of `wan` in the download command and config path for LTX. LTX also needs `ED_LTX_GEMMA_TOKENIZER=packs/ltx/cpu-bf16/assets/ltx25-tokenizer.json` when starting the server.

```sh
backend=cpu
device=cpu
sdk="$PWD/build/edge-wan-cpu"
python3 tools/get_model.py wan --backend "$backend" --precision bf16
LD_LIBRARY_PATH="$sdk/lib:$sdk/lib64${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}" \
  ED_BACKEND="$device" ED_DISABLE_CUDNN_SDPA=1 \
  "build/video-$backend/bin/multimodal-server" --config "packs/wan/$backend-bf16/server.json"
```

## C API

The [C header](../core/include/multimodal.h) defines model loading, requests, streaming events and cancellation for native clients.
