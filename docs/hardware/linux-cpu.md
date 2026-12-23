# Linux CPU

## What you need

- 64-bit Linux on x86-64 with AVX2, or on ARM64 (NEON).
- glibc 2.38 or newer: Raspberry Pi OS 13, Debian 13, Ubuntu 24.04 or later.
- `curl`.

No driver is needed. For an x86-64 CPU without AVX2, see [Build from source](../build.md#cpu).

## Install

```sh
curl -fsSL https://raw.githubusercontent.com/KittenML/multimodal.cpp/main/install.sh | sh
export PATH="${MULTIMODAL_PREFIX:-$HOME/.local}/bin:$PATH"
```

On a machine with an NVIDIA or AMD GPU, the installer picks the GPU build. To install the CPU build there, run this instead.

```sh
curl -fsSL https://raw.githubusercontent.com/KittenML/multimodal.cpp/main/install.sh | sh -s -- --backend cpu
```

See [Install](../install.md) for the install location and how to uninstall.

## Run

```sh
multimodal run kokoro "Hello" -o hello.wav
```

The first run downloads Kokoro. Set threads with `--threads N`. See the [CLI reference](../cli.md) and the [HTTP API](../server.md).

## Models

On x86-64, every catalog model runs on the CPU. On ARM64, all of them run except Chatterbox Turbo cloning (`chatterbox-turbo-clone`), the NeMo Hindi IndicConformer (`indic-conformer-nemo-hi`), Kyutai TTS, Nemotron 3.5 ASR, Parakeet, Qwen3-ASR, VieNeu V3 Turbo and AST AudioSet (`ast-audioset`).

A Raspberry Pi 4 (Armv8.0) runs Kokoro, KittenTTS 0.8 and KittenTTS 2 Mini, Nano and Pico. KittenTTS 2 (GGUF), Chatterbox Turbo, OmniVoice, BreezeTTS 2 and Drama3 need a Raspberry Pi 5 or another Armv8.2 CPU with dot-product and FP16.

| Kind | Models |
|---|---|
| Speech | BreezeTTS 2, Chatterbox Turbo, Drama3 Small, KittenTTS 0.8 and 2, Kokoro, Kyutai TTS, Mithi V1 Flash †, OmniVoice, Qwen3-TTS Base and CustomVoice, Sano, VieNeu V3 Turbo |
| Transcription | Cohere Transcribe 2.0 and 2.0 Nano, IndicConformer 600M, KittenASR Tiny, Small Enhanced and Medium Enhanced, Nemotron 3.5 ASR, Parakeet TDT 0.6B v3, Qwen3-ASR 0.6B, Whisper large-v3-turbo |
| Image | FLUX.3 Image Klein, MiniMax-H3-Image †, Qwen Image 2.1 |
| Video | LTX-2.5, Wan2.2 TI2V-5B |
| Sound classification | AST AudioSet |

† Requires [local model setup](../build.md#model-builds). Run `multimodal list --all` for model IDs and `multimodal show <model>` for precisions.

## Benchmarks

Buffered p95 latency at concurrency 1, copied from the [benchmark table](../benchmarks.md). Bold marks the fastest engine in each row.

| Model | Hardware | Multimodal.cpp | Baselines |
|---|---|---|---|
| Kokoro | Ryzen 5 3600 · Linux CPU (6 cores) | **2,423.2 ms** | audio.cpp 6,580.7 ms · Official PyTorch (torch.compile) 5,521.8 ms |
| Chatterbox Turbo | Ryzen 5 3600 · Linux CPU (6 cores) | **4,263.0 ms** | audio.cpp 8,236.5 ms · Official PyTorch (torch.compile) 8,157.1 ms |
| Whisper large-v3-turbo | Ryzen 5 3600 · Linux CPU | **4,258 ms** | faster-whisper 7,809 ms · OpenAI PyTorch 7,097 ms |
| Parakeet TDT 0.6B v3 | Ryzen 5 3600 · Linux CPU | **1,170.8 ms** | audio.cpp 1,636.4 ms · NVIDIA NeMo 1,637.4 ms |
| IndicConformer 600M | Ryzen 5 3600 · Linux CPU | **670.0 ms** | IndicConformer.cpp 1,732.6 ms · Official NeMo 1,019.3 ms |
| Qwen Image 2.1 | Xeon 8573C · Linux CPU (4 cores) | **13,469.0 ms** | stable-diffusion.cpp 112,906.4 ms · Official PyTorch (torch.compile) 16,077.4 ms |

Rows labelled `Linux CPU` in the [benchmark table](../benchmarks.md) cover memory and sustained load as well.
