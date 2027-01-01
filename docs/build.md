# Build from source

The release build:

- compiles the CLI and the runners for the selected platform and backend, including CPU fallbacks where the package provides them.
- builds the runner dependencies from the [release recipes](../packaging/runners.json).

For prebuilt binaries, see [Install](install.md). To build only one engine, see [Smaller builds](#smaller-builds).

Install CMake 3.28+, Git, Python 3.11+ and a C++20 toolchain, then clone the repository. Run the build commands from its root.

```sh
git clone https://github.com/KittenML/multimodal.cpp.git
cd multimodal.cpp
```

## CPU

On Ubuntu 24.04, install the [Rust toolchain](https://rustup.rs/) and put Cargo on your path. Run the dependency installer and build the package.

```sh
bash tools/release_linux_deps.sh
bash tools/package_release.sh local linux-x64 cpu dist
```

| For | Do |
|---|---|
| Linux ARM64 | Use `linux-arm64` in the package command |
| An x86-64 CPU without AVX2 | Use the [development preset](#development-builds) with `-DMM_CPU_ISA=GENERIC` |

A package built this way needs the glibc of the system that built it, or newer. The release builds its Linux CPU packages in a Debian 12 image, so that they run on Debian 12 (glibc 2.36) and later. To do the same with Docker:

```sh
docker run --rm --init -v "$PWD:/src" -w /src -e MULTIMODAL_BACKEND=cpu \
  gcc:14-bookworm@sha256:5e927c284bf55a7dc796262e311a0703344f62f41f5621eb56843111b1d37e15 \
  bash tools/release_gpu_container.sh local linux-x64 cpu dist --glibc-floor 2.36
```

## Smaller builds

Build a package with just the engine you need.

### One line on Linux and Mac

This builds and installs it.

```sh
curl -fsSL https://raw.githubusercontent.com/KittenML/multimodal.cpp/main/install.sh | sh -s -- --only kokoro
export PATH="${MULTIMODAL_PREFIX:-$HOME/.local}/bin:$PATH"
multimodal run kokoro "Hello" -o hello.wav
```

- `kokoro` can be any runner from the [runner table](#runners) or any model name. Separate multiple names with commas.
- The script builds from `main`. Put a branch, tag or commit after the names to build that instead.
- It replaces what was installed before.
- It keeps its sources in `~/.cache/multimodal-build`, so a rerun is quicker.
- Allow 10 GB of free disk, or 30 GB for a GPU.

| Computer | Needs | Tried on |
|---|---|---|
| Linux CPU, x86-64 | Ubuntu 24.04 or newer, or Debian 12 or newer | Ubuntu 24.04, Debian 12 and 13 |
| Linux ARM64 | Ubuntu 24.04 or newer, or Debian 12 or newer | Ubuntu 24.04, Debian 12 |
| Raspberry Pi | Raspberry Pi OS 12 or 13 | the OS 12 userland in a container, not a Pi |
| NVIDIA (Linux x86-64) | The driver, a Turing (compute capability 7.5) or newer GPU, and Docker (needs glibc 2.38: Ubuntu 24.04, Debian 13 or newer) or CUDA toolkit 12.8 or a later 12.x | the toolkit, on an RTX A6000; Docker not tried on a GPU |
| AMD (Linux x86-64) | The driver, a [supported GPU](hardware/amd.md), and Docker (glibc 2.38 too) or the ROCm 7.2 toolkit | the toolkit, on an Instinct MI350X; Docker not tried on a GPU |
| Mac, Apple silicon | macOS 15 or later, the Xcode command line tools and Homebrew | an M6 Mac |

Missing tools:

- It lists the missing build tools, then installs them with `sudo apt-get` or `brew`.
- Where the system's CMake is older than 3.28, or for `vieneu`'s Rust, it keeps its own copy in that folder.
- It does not install Docker, a GPU toolkit, Homebrew or Xcode: it stops and says what to run.

### One line on Windows

In PowerShell, this builds and installs it.

```powershell
$env:MULTIMODAL_ONLY='kokoro'; & ([scriptblock]::Create((Invoke-RestMethod 'https://raw.githubusercontent.com/KittenML/multimodal.cpp/main/install.ps1')))
multimodal run kokoro "Hello" -o hello.wav
```

- `kokoro` can be any model name, or any runner from the [runner table](#runners), that has a Windows build.
- It builds from `main`. For another version set `$env:MULTIMODAL_VERSION` to a release tag, such as `v0.1.7`, or to a full commit hash.
- It builds for an NVIDIA GPU (driver 580 or newer) or for the CPU. AMD GPUs on Windows get a CPU build.
- It replaces what was installed before.
- It keeps its sources in `%LOCALAPPDATA%\mm-src`, so a rerun is quicker (`C:\mm-src-<number>` if that path has spaces or letters outside English).
- It needs Git, CMake, Python and the tools listed under [Windows](#windows), plus CUDA Toolkit 13.0 with an NVIDIA GPU. It prints the command for each one that is missing and installs none of them.
- The first Kokoro CPU build takes about 30 minutes on 8 cores. Allow 12 GB of free disk.
- Before you install a release again in the same window, run `Remove-Item Env:MULTIMODAL_ONLY`.
- Not yet run: NVIDIA inference on Windows, `--only video`, and the `winget` commands the script prints.

### Build by hand

Install `git` first if you don't have it (Raspberry Pi OS Lite doesn't). Start with:

```sh
git clone https://github.com/KittenML/multimodal.cpp.git
cd multimodal.cpp
```

Then run the command for your hardware.

```sh
# Linux CPU (Ubuntu 24.04 or Debian 13)
bash tools/release_linux_deps.sh && bash tools/package_release.sh local linux-x64 cpu dist --only kokoro

# Linux ARM64 and Raspberry Pi (Ubuntu 24.04, or Debian or Raspberry Pi OS 12 or 13)
bash tools/release_linux_deps.sh && bash tools/package_release.sh local linux-arm64 cpu dist --only kokoro

# NVIDIA (Linux with Docker)
docker run --rm -v "$PWD:/src" -w /src -e MULTIMODAL_BACKEND=cuda nvidia/cuda:12.8.1-devel-ubuntu24.04@sha256:4b9ed5fa8361736996499f64ecebf25d4ec37ff56e4d11323ccde10aa36e0c43 bash tools/release_gpu_container.sh local linux-x64 cuda dist --only kokoro

# AMD (Linux with Docker)
docker run --rm -v "$PWD:/src" -w /src -e MULTIMODAL_BACKEND=rocm rocm/dev-ubuntu-24.04:7.2.4@sha256:bdc8e61026cbb844ede93d44d2c50055f51ebb2041906b60182bf3bee3139054 bash tools/release_gpu_container.sh local linux-x64 rocm dist --only kokoro

# NVIDIA with the CUDA toolkit, without Docker
bash tools/release_linux_deps.sh && PATH="/usr/local/cuda/bin:$PATH" bash tools/package_release.sh local linux-x64 cuda dist --only kokoro

# AMD with ROCm 7.2.4 from AMD's apt repository, without Docker
MULTIMODAL_BACKEND=rocm bash tools/release_linux_deps.sh && PATH="/opt/rocm/bin:$PATH" LD_LIBRARY_PATH=/opt/rocm/lib bash tools/package_release.sh local linux-x64 rocm dist --only kokoro

# Mac, Apple silicon (after the Homebrew setup under "Metal")
bash tools/package_release.sh local macos-arm64 metal dist --only kokoro

# Android (on Ubuntu 24.04, after the NDK setup under "Android")
bash tools/package_release.sh local android-arm64 cpu dist --only kokoro

# iPhone (on a Mac with Xcode, after the Homebrew setup under "iPhone")
bash tools/package_release.sh local ios-arm64 metal dist --only kokoro
```

- On Debian and Raspberry Pi OS 12, `tools/release_linux_deps.sh` adds Debian's bookworm-backports source and installs CMake from it. The one-line install adds no source.
- Without Docker, run `tools/release_linux_deps.sh` first, as above.
- Outside Docker, `vieneu` also needs [Rust](https://rustup.rs/) with Cargo on your path. Without it, the Linux x86-64 `vieneu` package build stops and says that Rust is needed.

### Unpack and run

On Linux and Mac:

```sh
mkdir -p multimodal-local
tar -xzf dist/multimodal-local-*-kokoro.tar.gz -C multimodal-local
export PATH="$PWD/multimodal-local/bin:$PATH"
multimodal run kokoro "Hello" -o hello.wav
```

On Windows, after the tools listed under [Windows](#windows), in PowerShell 7 and a folder whose path has no spaces:

```powershell
./tools/release_windows_deps.ps1 -RuntimeFiles
python tools/package_release.py local windows-x64 cpu dist --only kokoro
Expand-Archive dist/multimodal-local-windows-x64-cpu-kokoro.zip multimodal-local
$env:PATH = "$PWD\multimodal-local\bin;$env:PATH"
multimodal run kokoro "Hello" -o hello.wav
```

- For NVIDIA on Windows, write `cuda` instead of `cpu`.
- An NVIDIA build also writes a `-runtime` archive with the CUDA libraries. If your computer doesn't have them, unpack it into the same folder. On Windows, also add `multimodal-local\libexec\multimodal\runtime` to `PATH`.
- Android packages run on the phone ([Android guide](hardware/android.md)), and so does the iPhone app ([iPhone guide](hardware/iphone.md#build-the-runner-app)).

### Runners

| Runner | Models |
|---|---|
| `kitten-tts` | Kitten TTS 0.8, Kitten TTS 2 (mini, nano, pico) |
| `kitten-asr` | Kitten ASR |
| `kokoro` | Kokoro |
| `whisper` | Whisper base, small, large-v3 and large-v3 turbo |
| `cohere-asr` | Cohere Transcribe 2.0 and Nano; Nemotron 3.5 ASR and AST AudioSet (Linux, macOS, Android and Windows packages and the iPhone framework); Moonshine Streaming, Nemotron 3 Diarization, pyannote Community-1 and WeSpeaker ResNet34-LM (Linux, macOS, Android and Windows packages and the iPhone framework). Qwen3-ForcedAligner (the same packages; on a GPU, Metal, and CUDA and ROCm under Linux x86-64) |
| `gguf-asr` | Qwen3-ASR 0.6B, Parakeet TDT 0.6B v3, Parakeet Ultra |
| `ggml-tts` | OmniVoice, BreezeTTS 2, Drama3 Small, Kitten TTS 2 GGUF (`q8_0`) |
| `image` | Qwen Image 2.1, FLUX.3 Image Klein, Ideogram 4.6 dev, MiniMax-H3-Image; FLUX.2 Klein, Z-Image Turbo and Qwen Image 2.1 Turbo (Linux, Windows, Android and macOS packages); Real-ESRGAN (Linux, Windows CPU, Android and macOS packages) |
| `indic` | IndicConformer 600M; IndicConformer Hindi (NeMo; Linux, macOS, Windows and Android packages only) |
| `kitten2` | Kitten TTS 2 GGUF (`ternary`): Linux, Windows, macOS, Android and iPhone |
| `kyutai` | Kyutai TTS 1.6B |
| `mithi` | Mithi |
| `qwen-tts` | Qwen3-TTS |
| `sano` | Sano |
| `tinyasr` | TinyASR (Linux x86-64 and ARM64 CPU, Windows, macOS, Android and iPhone; CUDA on Linux and Windows; ROCm on Linux) |
| `turbo` | Chatterbox Turbo; Chatterbox Turbo voice cloning (`chatterbox-turbo-clone`; Linux, macOS, Windows and Android packages on the CPU, the Linux x86-64 and Windows CUDA packages also on NVIDIA, and the iPhone framework with Metal) |
| `video` | Wan2.2 TI2V-5B, LTX-2.5 |
| `vieneu` | VieNeu |
| `wan` | Wan2.1 T2V 1.3B, Wan2.2 T2V A14B. Select it with `--only wan2.1` or `--only wan2.2-t2v-a14b`. The `wan` selector is the Wan2.2 TI2V-5B alias. |

### Choose runners

Add `--only` to any desktop, Android or iPhone package command.

- Put several names in quotes, such as `--only "kokoro,whisper"`.
- A name is a runner from the table, or a model, alias or `model:precision` that the CLI takes, such as `kitten-tts-nano-0.8` or `kitten-tts-2-gguf:ternary`. The package then gets the runners that model or precision uses on that platform.
- Not every platform has every one: for a name it lacks, the command stops and lists the ones it has.
- eSpeak NG is left out unless the package has the `kokoro` or `sano` runner.
- The archive name ends in the runner names, such as `-kokoro`.

`--kitten`, used in place of `--only`, picks the runners `kitten-tts`, `kitten-asr` and `kitten2`, or those of them that the platform has. Its archive name ends in `-kitten`.

## CUDA

On Linux x86-64 with Docker, use the CUDA 12.8 build image from the release workflow. Install a compatible [NVIDIA driver](hardware/nvidia.md#what-you-need) on the machine that runs the package.

```sh
docker run --rm -v "$PWD:/src" -w /src -e MULTIMODAL_BACKEND=cuda \
  nvidia/cuda:12.8.1-devel-ubuntu24.04@sha256:4b9ed5fa8361736996499f64ecebf25d4ec37ff56e4d11323ccde10aa36e0c43 \
  bash tools/release_gpu_container.sh local linux-x64 cuda dist
```

For a single architecture, pass it to the container as `-e CUDAARCHS=89` for an RTX 4090, for example.

## ROCm / HIP

On Linux x86-64 with Docker, use the ROCm 7.2 build image from the release workflow. Install a compatible [AMD driver](hardware/amd.md#what-you-need) on the machine that runs the package.

```sh
docker run --rm -v "$PWD:/src" -w /src -e MULTIMODAL_BACKEND=rocm \
  rocm/dev-ubuntu-24.04:7.2.4@sha256:bdc8e61026cbb844ede93d44d2c50055f51ebb2041906b60182bf3bee3139054 \
  bash tools/release_gpu_container.sh local linux-x64 rocm dist
```

For a single architecture, pass it to the container as `-e HIPARCHS=gfx1100` for an RX 7900 XTX, for example. On WSL2, follow the [WSL2 driver setup](hardware/amd.md#wsl2).

## Metal

On Apple silicon, install Xcode Command Line Tools and Homebrew. The Metal package includes CPU runners. Homebrew's libraries are built for your Mac's macOS, so a package you build targets that major version or newer.

```sh
brew install bash cmake ninja boost nlohmann-json coreutils libomp openblas libpng icu4c pkgconf lame opus nasm rust
export PATH="$(brew --prefix)/bin:$(brew --prefix coreutils)/libexec/gnubin:$PATH"
export ICU_ROOT="$(brew --prefix icu4c)" CMAKE_PREFIX_PATH="$(brew --prefix libomp)" MACOSX_DEPLOYMENT_TARGET="$(sw_vers -productVersion | cut -d. -f1).0"
bash tools/package_release.sh local macos-arm64 metal dist
```

Homebrew libraries are built for the macOS they are installed on, so the package you build needs that macOS version or later. Released packages are built on macOS 15 and need macOS 15 or later.

## Windows

Install these tools:

| Tool | Needed for |
|---|---|
| Visual Studio 2022 Build Tools with **Desktop development with C++** | Every build |
| Ninja, [Rust](https://rustup.rs/) and PowerShell 7 | Every build |
| LLVM 22.1.8 and 7-Zip | CPU and CUDA packages with Cohere, Whisper, TinyASR, the image or video models or IndicConformer |
| The bash of [Git for Windows](https://gitforwindows.org/) | The video runner |

1. Start PowerShell 7 from an x64 Visual Studio developer prompt.
2. Put LLVM first on `PATH` and add the 7-Zip folder to it.
3. Check that `clang --version` and `7z` run.

The release recipe downloads LLVM's OpenMP library for the packages that need LLVM.

```powershell
./tools/release_windows_deps.ps1 -RuntimeFiles
python tools/package_release.py local windows-x64 cpu dist
```

For Windows CUDA:

- Install CUDA Toolkit 13.0 with Visual Studio integration and a compatible driver.
- Set `$env:CUDA_PATH` to the toolkit directory and use `cuda` in the package command.
- The CUDA package defaults to compute capability 8.9. For another GPU, set `$env:CUDAARCHS`, such as `86` for an RTX 3090.

## Android

On Ubuntu 24.04 x86-64, install the [Rust toolchain](https://rustup.rs/), put Cargo on your path, and set `ANDROID_NDK` to the Android NDK r27c directory.

```sh
bash tools/release_linux_deps.sh
rustup target add aarch64-linux-android
bash tools/package_release.sh local android-arm64 cpu dist
```

See the [Android guide](hardware/android.md) to run the package or build the Android library for your own app.

## iPhone

Use a Mac with Xcode and Homebrew. The build includes all iPhone runner frameworks from the release recipes.

```sh
brew install bash cmake ninja llvm@19 lld@19 boost nlohmann-json
bash tools/package_release.sh local ios-arm64 metal dist
```

- This writes `dist/multimodal-local-ios-arm64.ipa` and, beside it, `multimodal-local-ios-arm64.json`.
- Add `--only` for a smaller app with just the runners you name, such as `--only whisper`. Its file name ends in `-whisper`.
- See the [iPhone guide](hardware/iphone.md#build-the-runner-app) to install and use the app.

## Run the build

Archives are in `dist`. Extract the archive and run the CLI in its `bin` directory. Use `multimodal pull <model>` to download weights, and see the [model guides](models/) for run and serve commands.

## Model builds

Models that prepare weights locally print setup instructions from `multimodal pull`. Install `uv` for preparation and follow the model publisher’s access instructions for gated weights.

| Model | Extra step | Command |
|---|---|---|
| [MiniMax-H3-Image](models/minimax-h3.md) | Convert the publisher weights | `python3 tools/get_model.py minimax-h3 --backend cpu` |

### Qwen3-TTS 1.7B

`multimodal pull` downloads ready weights. To rebuild them from the publisher's, use the converter of the pinned [qwentts.cpp](https://github.com/ServeurpersoCom/qwentts.cpp) revision, then make each talker precision. Run from the Multimodal.cpp root, with `uv`, CMake and a C++ compiler.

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
qwentts.cpp/.venv/bin/hf download Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice --revision 0c0e3051f131929182e2c023b9537f8b1c68adfe --local-dir qwentts.cpp/checkpoints/Qwen3-TTS-12Hz-1.7B-CustomVoice
qwentts.cpp/.venv/bin/hf download Qwen/Qwen3-TTS-12Hz-1.7B-VoiceDesign --revision 5ecdb67327fd37bb2e042aab12ff7391903235d3 --local-dir qwentts.cpp/checkpoints/Qwen3-TTS-12Hz-1.7B-VoiceDesign
(cd qwentts.cpp && .venv/bin/python convert.py)
for model in base customvoice voicedesign; do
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

The [CMake presets](../CMakePresets.json) configure the base development and test targets.

For a standalone server:

- Use the runner's configure options in the [release recipes](../packaging/runners.json).
- Set `MULTIMODAL_RUNNER_DIR` to the directory containing your server, or to a directory with one subdirectory per runner.
- A program of your own in its place must print a line with `"event":"ready"` once it listens on the port that it was given.

The [C header](../core/include/multimodal.h) defines model loading, requests, streaming events and cancellation for native clients.
