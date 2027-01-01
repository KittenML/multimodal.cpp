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

The installer:

- picks CUDA when `nvidia-smi` lists a GPU of compute capability 8.9 or newer (RTX 40 series, L4), and CPU otherwise. On an older NVIDIA GPU it says why.
- checks SHA-256.
- installs under `%LOCALAPPDATA%\Programs\Multimodal.cpp` and adds its `bin` directory to your user PATH.

With an RTX 20 or 30 series card you can instead [build an engine from source](../build.md#smaller-builds) for it. To uninstall, see [Install](../install.md#uninstall).

## Run

```powershell
multimodal run kokoro "Hello" -o hello.wav
```

Choose a GPU with `--device cuda:N` or the CPU with `--device cpu`. See the [CLI reference](../cli.md).

## Models

These models run on an NVIDIA GPU.

| Kind | Models |
|---|---|
| Speech | BreezeTTS 2, Chatterbox and Chatterbox Multilingual, Chatterbox Turbo and its voice cloning model, Drama3 Small, KittenTTS 2 GGUF, Kokoro, OmniVoice, Pokka Mini, Qwen3-TTS Base and CustomVoice, VieNeu V3 Turbo, VoxCPM2 |
| Music | [ACE-Step 1.5](../models/ace-step.md) |
| Transcription | KittenASR Tiny, Small Enhanced and Medium Enhanced, Moonshine Tiny, Small and Medium, Nemotron 3.5 ASR, Parakeet TDT 0.6B v3 and Parakeet Ultra, Qwen3-ASR 0.6B, TinyASR, Whisper base, small, large-v3 and large-v3-turbo |
| Speaker analysis | Nemotron 3 Diarization, pyannote Community-1, WeSpeaker |
| Audio classification | AST |
| Word timestamps | Qwen3-ForcedAligner 0.6B |
| Image | FLUX.2 Klein 4B, FLUX.3 Klein, MiniMax-H3-Image †, MOSS-Image SFT (`q4_k` and `q8_0`), Qwen Image 2.1, Qwen Image 2.1 Turbo, Z-Image Turbo |
| Upscaling | Real-ESRGAN |
| Video | [LTX-2.5](../models/ltx.md) and its fast version, [Wan2.1 T2V 1.3B](../models/wan21.md), [Wan2.2 TI2V-5B](../models/wan.md) |
| Background removal | [BiRefNet Lite](../models/birefnet.md) |

† Requires [local model setup](../build.md#model-builds). For a source build, see [Build from source](../build.md#windows).

- VieNeu V3 Turbo needs an NVIDIA GPU with compute capability 8.9 or newer. On older GPUs it runs on the CPU.
- Z-Image Turbo uses the CPU at `f32`.

These models run on the CPU:

| Kind | Models |
|---|---|
| Speech | BreezeTTS 2, Chatterbox and Chatterbox Multilingual, Chatterbox Turbo and its voice cloning model, Drama3 Small, KittenTTS 0.8, KittenTTS 2 GGUF, KittenTTS 2 Mini, Nano and Pico, Kokoro, Kyutai TTS, Mithi V1 Flash, OmniVoice, Pokka Mini, Qwen3-TTS Base and CustomVoice, Sano, VieNeu V3 Turbo, VoxCPM2 |
| Transcription | Cohere Transcribe 2.0 and 2.0 Nano, IndicConformer 600M and IndicConformer Hindi (NeMo), KittenASR Tiny, Small Enhanced and Medium Enhanced, Moonshine Tiny, Small and Medium, Nemotron 3.5 ASR, Parakeet TDT 0.6B v3, Qwen3-ASR 0.6B, TinyASR, Whisper base, small, large-v3 and large-v3-turbo |
| Speaker analysis | Nemotron 3 Diarization, pyannote Community-1, WeSpeaker |
| Audio classification | AST |
| Music | [ACE-Step 1.5](../models/ace-step.md) |
| Word timestamps | Qwen3-ForcedAligner 0.6B |
| Image | FLUX.2 Klein 4B, FLUX.3 Klein, MiniMax-H3-Image †, MOSS-Image SFT, Qwen Image 2.1, Qwen Image 2.1 Turbo, Z-Image Turbo |
| Video | [LTX-2.5](../models/ltx.md) and its fast version, [Wan2.1 T2V 1.3B](../models/wan21.md), [Wan2.2 TI2V-5B](../models/wan.md) |
| Upscaling | Real-ESRGAN |
| Background removal | [BiRefNet Lite](../models/birefnet.md) |

## Benchmarks

The [benchmark page](../benchmarks.md) has no Windows results yet.
