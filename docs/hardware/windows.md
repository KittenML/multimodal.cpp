# Windows

## What you need

- x64 Windows and PowerShell.
- For NVIDIA, a driver compatible with CUDA 13.0. The Windows CUDA download targets sm_89 (RTX 40 series and L4).

For Linux under WSL2, use the [NVIDIA](nvidia.md#what-you-need) or [AMD](amd.md#wsl2) guide.

## Install

Run in PowerShell.

```powershell
& ([scriptblock]::Create((Invoke-RestMethod 'https://raw.githubusercontent.com/KittenML/multimodal.cpp/main/install.ps1')))
```

The installer picks CUDA when `nvidia-smi` lists a GPU of compute capability 8.9 or newer (RTX 40 series, L4) and CPU otherwise. On an older NVIDIA GPU it says why; with an RTX 20 or 30 series card you can instead [build an engine from source](../build.md#smaller-builds) for it. It checks SHA-256, installs under `%LOCALAPPDATA%\Programs\Multimodal.cpp` and adds its `bin` directory to your user PATH. To uninstall, see [Install](../install.md#uninstall).

## Run

```powershell
multimodal run kokoro "Hello" -o hello.wav
```

Choose a GPU with `--device cuda:N` or the CPU with `--device cpu`. See the [CLI reference](../cli.md).

## Models

These models run on an NVIDIA GPU.

| Kind | Models |
|---|---|
| Speech | BreezeTTS 2, Chatterbox Turbo and its voice cloning model, Drama3 Small, KittenTTS 2 GGUF, Kokoro, OmniVoice, Qwen3-TTS Base and CustomVoice, VieNeu V3 Turbo |
| Transcription | KittenASR Tiny, Small Enhanced and Medium Enhanced, Moonshine Tiny, Small and Medium, Nemotron 3.5 ASR, Parakeet TDT 0.6B v3, Qwen3-ASR 0.6B, Whisper large-v3-turbo |
| Speaker analysis | Nemotron 3 Diarization, WeSpeaker |
| Audio classification | AST |
| Image | FLUX.2 Klein 4B, FLUX.3 Klein, MiniMax-H3-Image †, Qwen Image 2.1, Qwen Image 2.1 Turbo, Z-Image Turbo |
| Video | [LTX-2.5](../models/ltx.md) and its fast version, [Wan2.1 T2V 1.3B](../models/wan21.md), [Wan2.2 TI2V-5B](../models/wan.md) |

VieNeu V3 Turbo needs an NVIDIA GPU with compute capability 8.9 or newer. On older GPUs it runs on the CPU.

Z-Image Turbo uses the CPU at `f32`.

These models run on the CPU: Cohere Transcribe 2.0 and 2.0 Nano, IndicConformer 600M and IndicConformer Hindi (NeMo), KittenTTS 0.8 and KittenTTS 2 Mini, Nano and Pico, Kyutai TTS, [LTX-2.5](../models/ltx.md) and its fast version, Mithi V1 Flash †, Sano, Qwen3-TTS Base and CustomVoice, VieNeu V3 Turbo, [Wan2.1 T2V 1.3B](../models/wan21.md) and [Wan2.2 TI2V-5B](../models/wan.md).

Moonshine Tiny, Small and Medium, Nemotron 3.5 ASR, Nemotron 3 Diarization, WeSpeaker and AST also run on the CPU.

† Requires [local model setup](../build.md#model-builds). For a source build, see [Build from source](../build.md#windows).

## Benchmarks

Time to finish one request. Peak memory and how we measured are on the [benchmark page](../benchmarks.md).

| Model | Device | Setup | Engine | Time to finish |
|---|---|---|---|---|
| Wan2.1 T2V 1.3B | EPYC 9V45 Windows CPU | 416x240, 17 frames, 10 steps, mixed | Multimodal.cpp<br>stable-⁠diffusion.cpp | **628 s**<br>758 s |
| Wan2.1 T2V 1.3B | EPYC 9V45 Windows CPU | 416x240, 17 frames, 10 steps, 16-bit | Multimodal.cpp<br>stable-⁠diffusion.cpp<br>PyTorch | 437 s<br>552 s<br>**311 s** |
| Wan2.1 T2V 1.3B | EPYC 9V45 Windows CPU | 416x240, 17 frames, 10 steps, FP16 | Multimodal.cpp<br>stable-⁠diffusion.cpp<br>PyTorch | **643 s**<br>756 s<br>– |
| Wan2.1 T2V 1.3B | EPYC 9V45 Windows CPU | 416x240, 17 frames, 10 steps, 32-bit | Multimodal.cpp<br>stable-⁠diffusion.cpp<br>PyTorch | **508 s**<br>904 s<br>656 s |
| Wan2.1 T2V 1.3B | EPYC 9V45 Windows CPU | 416x240, 17 frames, 10 steps, 8-bit | Multimodal.cpp<br>stable-⁠diffusion.cpp | **512 s**<br>750 s |
| Wan2.1 T2V 1.3B | EPYC 9V45 Windows CPU | 416x240, 17 frames, 10 steps, 4-bit | Multimodal.cpp<br>stable-⁠diffusion.cpp | 282 s<br>**254 s** |
