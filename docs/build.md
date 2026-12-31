# Build from source

For prebuilt binaries, see [Install](install.md).

## Smaller builds

Build and install just the engine you need. This works on Linux and Mac.

```sh
curl -fsSL https://raw.githubusercontent.com/KittenML/multimodal.cpp/main/install.sh | sh -s -- --only kokoro
export PATH="${MULTIMODAL_PREFIX:-$HOME/.local}/bin:$PATH"
multimodal run kokoro "Hello" -o hello.wav
```

On Windows, run this in PowerShell. First install the tools listed under [Windows](#windows).

```powershell
$env:MULTIMODAL_ONLY='kokoro'; & ([scriptblock]::Create((Invoke-RestMethod 'https://raw.githubusercontent.com/KittenML/multimodal.cpp/main/install.ps1')))
multimodal run kokoro "Hello" -o hello.wav
```

- In place of `kokoro`, write a model name or a runner from the table below. Separate several names with commas.
- It builds `main`. For another version, put a branch, tag or commit after the names, or set `$env:MULTIMODAL_VERSION` on Windows.
- It replaces the installed version. To install a release again in the same PowerShell window, first run `Remove-Item Env:MULTIMODAL_ONLY`.
- It needs 10 to 12 GB of free disk, or 30 GB for a GPU.
- A first build can take long: about 30 minutes for Kokoro on 8 CPU cores, on Windows. Sources stay in `~/.cache/multimodal-build` (`%LOCALAPPDATA%\mm-src` on Windows); delete that folder to free the space.
- It lists missing build tools. On Linux and Mac it also installs them, but not Docker, a GPU toolkit, Homebrew or Xcode.

| Computer | Needs |
|---|---|
| Linux CPU | Ubuntu 24.04, Debian 12, Raspberry Pi OS 12, or newer |
| NVIDIA (Linux x86-64) | The driver, a GPU with compute capability 7.5 or newer, and CUDA Toolkit 12.8 or Docker (on Ubuntu 24.04, Debian 13 or newer) |
| AMD (Linux x86-64) | The driver, a [supported GPU](hardware/amd.md), and ROCm 7.2 or Docker (on Ubuntu 24.04, Debian 13 or newer) |
| Mac, Apple silicon | macOS 15 or later, the Xcode command line tools and Homebrew |
| Windows | An NVIDIA GPU with driver 580 or newer and CUDA Toolkit 13.0, or a CPU. AMD GPUs use the CPU build |

Building with Docker for a GPU, running on NVIDIA under Windows, and building on a Raspberry Pi board are not verified yet.

| Runner | Models |
|---|---|
| `kitten-tts` | KittenTTS 0.8, KittenTTS 2 Mini, Nano and Pico |
| `kitten2` | KittenTTS 2 GGUF (`ternary`) |
| `kitten-asr` | KittenASR |
| `kokoro` | Kokoro |
| `whisper` | Whisper large-v3-turbo |
| `cohere-asr` | Cohere Transcribe 2.0 and Nano, Nemotron 3.5 ASR, Moonshine Streaming, Nemotron 3 Diarization, WeSpeaker, AST AudioSet |
| `gguf-asr` | Qwen3-ASR 0.6B, Parakeet TDT 0.6B v3 |
| `ggml-tts` | OmniVoice, BreezeTTS 2, Drama3 Small, KittenTTS 2 GGUF (`q8_0`) |
| `image` | Qwen Image 2.1 and Turbo, FLUX.3 Image Klein, FLUX.2 Klein, Z-Image Turbo, Ideogram 4.6 dev, MiniMax-H3-Image |
| `indic` | IndicConformer 600M and Hindi (NeMo) |
| `kyutai` | Kyutai TTS 1.6B |
| `mithi` | Mithi |
| `qwen-tts` | Qwen3-TTS |
| `sano` | Sano |
| `turbo` | Chatterbox Turbo and its voice cloning model |
| `video` | Wan2.2 TI2V-5B, LTX-2.5 |
| `vieneu` | VieNeu |

If a platform lacks a runner, the command stops and lists the ones it has.

## Build a package

Install CMake 3.28+, Git, Python 3.11+ and a C++20 toolchain, then clone the repository. Run the commands below from its root.

```sh
git clone https://github.com/KittenML/multimodal.cpp.git
cd multimodal.cpp
```

Each command writes an archive to `dist`. Add `--only kokoro` for a smaller one, or `--kitten` for the KittenML models only.

Without Docker, the VieNeu engine also needs [Rust](https://rustup.rs/) with Cargo on your path.

## CPU

On Ubuntu 24.04, install the [Rust toolchain](https://rustup.rs/), then build. On Linux ARM64, use `linux-arm64`.

```sh
bash tools/release_linux_deps.sh
bash tools/package_release.sh local linux-x64 cpu dist
```

On Debian and Raspberry Pi OS 12, the first script adds Debian's bookworm-backports source to get a newer CMake.

For an x86-64 CPU without AVX2, use the [development preset](#development-builds) with `-DMM_CPU_ISA=GENERIC`.

The package needs the glibc of the system that built it, or newer. To run on Debian 12 too, build in Docker.

```sh
docker run --rm --init -v "$PWD:/src" -w /src -e MULTIMODAL_BACKEND=cpu \
  gcc:14-bookworm@sha256:5e927c284bf55a7dc796262e311a0703344f62f41f5621eb56843111b1d37e15 \
  bash tools/release_gpu_container.sh local linux-x64 cpu dist --glibc-floor 2.36
```

## CUDA

On Linux x86-64 with Docker:

```sh
docker run --rm -v "$PWD:/src" -w /src -e MULTIMODAL_BACKEND=cuda \
  nvidia/cuda:12.8.1-devel-ubuntu24.04@sha256:4b9ed5fa8361736996499f64ecebf25d4ec37ff56e4d11323ccde10aa36e0c43 \
  bash tools/release_gpu_container.sh local linux-x64 cuda dist
```

With CUDA Toolkit 12.8 and no Docker, first add [NVIDIA's apt repository](https://developer.nvidia.com/cuda-downloads) for cuDNN. Only Chatterbox Turbo needs it: with `--only` another engine, leave out `MULTIMODAL_BACKEND=cuda`.

```sh
MULTIMODAL_BACKEND=cuda bash tools/release_linux_deps.sh
PATH="/usr/local/cuda/bin:$PATH" bash tools/package_release.sh local linux-x64 cuda dist
```

To build for one GPU, set `CUDAARCHS` to its compute capability, such as `89` for an RTX 4090 (`-e CUDAARCHS=89` with Docker). The computer that runs the package needs an [NVIDIA driver](hardware/nvidia.md#what-you-need).

## ROCm / HIP

On Linux x86-64 with Docker:

```sh
docker run --rm -v "$PWD:/src" -w /src -e MULTIMODAL_BACKEND=rocm \
  rocm/dev-ubuntu-24.04:7.2.4@sha256:bdc8e61026cbb844ede93d44d2c50055f51ebb2041906b60182bf3bee3139054 \
  bash tools/release_gpu_container.sh local linux-x64 rocm dist
```

With ROCm 7.2.4 from AMD's apt repository and no Docker:

```sh
MULTIMODAL_BACKEND=rocm bash tools/release_linux_deps.sh
PATH="/opt/rocm/bin:$PATH" LD_LIBRARY_PATH=/opt/rocm/lib bash tools/package_release.sh local linux-x64 rocm dist
```

To build for one GPU, set `HIPARCHS` to its `gfx` target, such as `gfx1100` for an RX 7900 XTX. The computer that runs the package needs an [AMD driver](hardware/amd.md#what-you-need). For WSL2, see the [driver setup](hardware/amd.md#wsl2).

## Metal

On Apple silicon, install Xcode Command Line Tools and Homebrew. The package needs the macOS version that it was built on, or later.

```sh
brew install bash cmake ninja boost nlohmann-json coreutils libomp openblas libpng icu4c pkgconf lame opus nasm rust
export PATH="$(brew --prefix)/bin:$(brew --prefix coreutils)/libexec/gnubin:$PATH"
export ICU_ROOT="$(brew --prefix icu4c)" CMAKE_PREFIX_PATH="$(brew --prefix libomp)" MACOSX_DEPLOYMENT_TARGET="$(sw_vers -productVersion | cut -d. -f1).0"
bash tools/package_release.sh local macos-arm64 metal dist
```

## Windows

Install these first:

- Visual Studio 2022 Build Tools with **Desktop development with C++**
- Ninja, [Rust](https://rustup.rs/) and PowerShell 7
- LLVM 22.1.8 and 7-Zip on `PATH`, LLVM first, for Cohere, Whisper, IndicConformer, and the image and video models
- [Git for Windows](https://gitforwindows.org/), for the video models

Start PowerShell 7 from an x64 Visual Studio developer prompt, in a folder whose path has no spaces.

```powershell
./tools/release_windows_deps.ps1 -RuntimeFiles
python tools/package_release.py local windows-x64 cpu dist
```

For NVIDIA, install CUDA Toolkit 13.0 with Visual Studio integration, set `$env:CUDA_PATH` to its directory and use `cuda` in the command. For a GPU older than the RTX 40 series, also set `$env:CUDAARCHS`, such as `86` for an RTX 3090.

## Android

On Ubuntu 24.04 x86-64, install the [Rust toolchain](https://rustup.rs/) and set `ANDROID_NDK` to the Android NDK r27c directory.

```sh
bash tools/release_linux_deps.sh
rustup target add aarch64-linux-android
bash tools/package_release.sh local android-arm64 cpu dist
```

See the [Android guide](hardware/android.md) to run the package or build the Android library for your own app.

## iPhone

Use a Mac with Xcode and Homebrew.

```sh
brew install bash cmake ninja llvm@19 lld@19 boost nlohmann-json
bash tools/package_release.sh local ios-arm64 metal dist
```

This writes `dist/multimodal-local-ios-arm64.ipa` and a `.json` file. See the [iPhone guide](hardware/iphone.md#build-the-runner-app) to install and use the app.

## Run the build

On Linux and Mac, unpack the archive and run it. This is the archive of a `--only kokoro` build.

```sh
mkdir -p multimodal-local
tar -xzf dist/multimodal-local-*-kokoro.tar.gz -C multimodal-local
export PATH="$PWD/multimodal-local/bin:$PATH"
multimodal run kokoro "Hello" -o hello.wav
```

On Windows:

```powershell
Expand-Archive dist/multimodal-local-windows-x64-cpu-kokoro.zip multimodal-local
$env:PATH = "$PWD\multimodal-local\bin;$env:PATH"
multimodal run kokoro "Hello" -o hello.wav
```

An NVIDIA build also writes a `-runtime` archive with the CUDA libraries. If your computer does not have them, unpack it into the same folder. On Windows, also add `multimodal-local\libexec\multimodal\runtime` to `PATH`.

## Model builds

`multimodal pull` prints the setup for models that prepare their weights on your computer. Install `uv` first.

| Model | Extra step | Command |
|---|---|---|
| [MiniMax-H3-Image](models/minimax-h3.md) | Convert the publisher weights | `python3 tools/get_model.py minimax-h3 --backend cpu` |

### Qwen3-TTS 1.7B

`multimodal pull` downloads ready weights. To make them again from the publisher's, run this from the Multimodal.cpp root.

```sh
git init qwentts.cpp
git -C qwentts.cpp fetch --depth 1 https://github.com/ServeurpersoCom/qwentts.cpp.git 2edb35f87b709a070b2d5379f77e5c52a1daa585
git -C qwentts.cpp checkout FETCH_HEAD
git -C qwentts.cpp submodule update --init --recursive --depth 1
cmake -S qwentts.cpp -B qwentts.cpp/build -DCMAKE_BUILD_TYPE=Release
cmake --build qwentts.cpp/build --target quantize --parallel 8
uv venv qwentts.cpp/.venv -p 3.12
uv pip install -p qwentts.cpp/.venv torch --index-url https://download.pytorch.org/whl/cpu
uv pip install -p qwentts.cpp/.venv gguf==0.19.0 safetensors numpy==1.26.4 huggingface_hub
# The converter drops the merge rules that begin with "#", so text with "#" is tokenized unlike the publisher.
sed -i.bak 's/if ln and not ln.startswith("#")\]/if ln and not ln.startswith("#version")]/' qwentts.cpp/convert.py
qwentts.cpp/.venv/bin/hf download Qwen/Qwen3-TTS-12Hz-1.7B-Base --revision fd4b254389122332181a7c3db7f27e918eec64e3 --local-dir qwentts.cpp/checkpoints/Qwen3-TTS-12Hz-1.7B-Base
qwentts.cpp/.venv/bin/hf download Qwen/Qwen3-TTS-12Hz-1.7B-VoiceDesign --revision 5ecdb67327fd37bb2e042aab12ff7391903235d3 --local-dir qwentts.cpp/checkpoints/Qwen3-TTS-12Hz-1.7B-VoiceDesign
(cd qwentts.cpp && .venv/bin/python convert.py)
for model in base voicedesign; do
  f32=qwentts.cpp/models/qwen-talker-1.7b-$model-F32.gguf
  name=qwen3-tts-12hz-1.7b-$model-talker
  cp $f32 $name-f32.gguf
  qwentts.cpp/build/quantize $f32 $name-bf16.gguf BF16
  qwentts.cpp/build/quantize $f32 $name-q8_0.gguf Q8_0
  qwentts.cpp/build/quantize $f32 $name-q4_k_m.gguf Q4_K_M
  qwentts.cpp/.venv/bin/python tools/gguf_retype.py $f32 $name-f16.gguf --type f16
done
```

The codec is the one the 0.6B models use.

## Development builds

The [CMake presets](../CMakePresets.json) configure the base development and test targets. For a standalone server, use the runner's configure options in the [release recipes](../packaging/runners.json).

Set `MULTIMODAL_RUNNER_DIR` to the directory containing your server, or to a directory with one subdirectory per runner. A program of your own must print a line with `"event":"ready"` once it listens on the port that it was given.

The [C header](../core/include/multimodal.h) defines model loading, requests, streaming events and cancellation for native clients.
