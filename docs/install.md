# Install

Each hardware guide lists what you need, the install command, an example run and the models that run there.

| Hardware | Guide |
|---|---|
| Linux CPU (x86-64 or ARM64) | [Linux CPU](hardware/linux-cpu.md) |
| NVIDIA GPU | [NVIDIA (CUDA)](hardware/nvidia.md) |
| AMD GPU | [AMD (ROCm)](hardware/amd.md) |
| Mac with Apple silicon | [Apple Silicon (Mac)](hardware/mac.md) |
| Windows | [Windows](hardware/windows.md) |
| Android | [Android](hardware/android.md) |
| iPhone | [iPhone](hardware/iphone.md) |

## Linux and macOS

Install `curl` before running these commands.

```sh
curl -fsSL https://raw.githubusercontent.com/KittenML/multimodal.cpp/main/install.sh | sh
export PATH="${MULTIMODAL_PREFIX:-$HOME/.local}/bin:$PATH"
```

- The installer checks the download's SHA-256 and puts `multimodal` in `~/.local/bin`.
- Set `MULTIMODAL_PREFIX` to use a different absolute directory, then add its `bin` directory to your PATH.
- An update removes the earlier versions.

| Platform | What the installer picks |
|---|---|
| Linux x86-64 | CUDA if `nvidia-smi -L` finds a GPU, then ROCm if an AMD GPU and `/dev/kfd` are present. Otherwise CPU. |
| Linux ARM64 | CPU with NEON. |
| Apple silicon | Metal and CPU in one download. |

### System requirements

| Download | Needs |
|---|---|
| Linux packages | A 64-bit system |
| Linux CPU | glibc 2.36 or newer, such as Debian 12, Raspberry Pi OS 12 or Ubuntu 24.04 |
| Linux CUDA and ROCm | glibc 2.38 or newer, such as Debian 13 or Ubuntu 24.04 |
| macOS | macOS 15 or later |

On Debian 12 with a GPU the installer says so and takes the CPU download. On older systems [build from source](build.md).

### GPU without a working driver

When an NVIDIA or AMD GPU is there without a working driver:

- The installer and `multimodal` say so and print the command that fixes it.
- `--backend cuda` then stops before downloading.
- `multimodal run` refuses a GPU model; `multimodal pull` still downloads it.
- After installing a driver, run the installer again to get the GPU package.
- When the NVIDIA driver is loaded and only `nvidia-smi` fails or does not answer, they say that and go on.

### Choose the build

On Linux x86-64, pass `--backend cpu`, `--backend cuda` or `--backend rocm` to override detection. This command installs the CPU build.

```sh
curl -fsSL https://raw.githubusercontent.com/KittenML/multimodal.cpp/main/install.sh | sh -s -- --backend cpu
```

## Windows

Run in PowerShell on x64 Windows.

```powershell
& ([scriptblock]::Create((Invoke-RestMethod 'https://raw.githubusercontent.com/KittenML/multimodal.cpp/main/install.ps1')))
```

The installer:

- picks CUDA when `nvidia-smi` lists a GPU of compute capability 8.9 or newer (RTX 40 series, L4), and CPU otherwise,
- checks SHA-256,
- installs under `%LOCALAPPDATA%\Programs\Multimodal.cpp` and adds its `bin` directory to your user PATH.

See the [Windows guide](hardware/windows.md) for GPU requirements and models.

## Android and iPhone

| Phone | How to install | Guide |
|---|---|---|
| Android | Run the Linux installer in Termux, or copy the Android archive over adb | [Android](hardware/android.md) |
| iPhone | Install Multimodal.cpp on your computer and run with `--device iphone`. The desktop package includes the runner app. A Linux computer needs glibc 2.38 or newer for this. | [iPhone](hardware/iphone.md) |

## What's included

Each download includes:

- the CLI and model runtimes,
- eSpeak NG with its data, and LGPL FFmpeg,
- OpenMP libraries where needed.

| GPU package | Also has |
|---|---|
| CUDA and ROCm | CPU support |
| CUDA | The installer downloads a separate runtime when compatible CUDA libraries are missing |
| ROCm | The archive includes its GPU libraries |

Model files download on first use or with `multimodal pull`. See [runtime licences](licences.md#bundled-runtimes).

## CPU and GPU support

- x86-64 downloads require AVX2. For an older CPU, see [Build from source](build.md#cpu).
- CPU and Metal need no separate driver.
- For GPU drivers, WSL2 setup and supported GPU generations, see [NVIDIA](hardware/nvidia.md#what-you-need) and [AMD](hardware/amd.md#what-you-need).
- GPU support depends on the model and GPU architecture. Use `--device cpu` to select a CPU build of the model if available.

## After installing

Generate speech. The first run downloads the model.

```sh
multimodal run kokoro "Hello from Multimodal.cpp" -o hello.wav
```

Start an OpenAI-compatible server on `127.0.0.1:8000`.

```sh
multimodal serve
```

In another terminal, request a WAV file.

```sh
curl -fsS http://127.0.0.1:8000/v1/audio/speech \
  -H 'Content-Type: application/json' \
  -d '{"model":"kokoro","input":"Hello","voice":"af_heart","response_format":"wav"}' \
  -o hello.wav
```

In PowerShell, request the WAV file with `Invoke-WebRequest`.

```powershell
Invoke-WebRequest -UseBasicParsing -Uri 'http://127.0.0.1:8000/v1/audio/speech' -Method Post -ContentType 'application/json; charset=utf-8' -Body '{"model":"kokoro","input":"Hello","voice":"af_heart","response_format":"wav"}' -OutFile hello.wav
```

List the models you have downloaded.

```sh
multimodal list
```

See the [CLI guide](cli.md) for every command and option.

To check that your machine computes a model correctly, see [verify](../verify/README.md).

## Uninstall

Stop any running `multimodal` processes first. On Linux and macOS, remove the binary link and the installed releases. If you chose a custom prefix, use the same `MULTIMODAL_PREFIX` value.

```sh
prefix="${MULTIMODAL_PREFIX:-$HOME/.local}"
rm -f "$prefix/bin/multimodal"
rm -rf "$prefix/lib/multimodal/releases"
```

On Windows, run the following in PowerShell, then open a new terminal to load the updated PATH.

```powershell
$installDir = Join-Path $env:LOCALAPPDATA 'Programs\Multimodal.cpp'
$bin = Join-Path $installDir 'bin'
Remove-Item -LiteralPath $installDir -Recurse -Force
$userPath = [Environment]::GetEnvironmentVariable('Path', 'User')
[Environment]::SetEnvironmentVariable('Path', (($userPath -split ';' | Where-Object { $_ -ne $bin }) -join ';'), 'User')
```

To delete downloaded models and logs as well, remove the [cache directory](cli.md#files-and-offline-use).
