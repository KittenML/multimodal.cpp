# NVIDIA (CUDA)

## What you need

- Linux x86-64 with an NVIDIA driver compatible with CUDA 12.8. For Windows, see [Windows](windows.md).
- If Linux reports `cudaErrorCompatNotSupportedOnDevice`, ensure the installed NVIDIA driver's `libcuda.so.1` takes precedence over the CUDA forward compatibility library.
- On WSL2, use the Windows NVIDIA driver. [CUDA on WSL2](https://docs.nvidia.com/cuda/wsl-user-guide/)
- `curl`.

The Linux CUDA package includes CPU support. The installer downloads CUDA libraries when compatible versions are missing. The package targets these GPU architectures.

| Compute capability | Example GPUs |
|---|---|
| sm_75 | T4, RTX 20 series |
| sm_80 | A100 |
| sm_86 | RTX 30 series |
| sm_89 | RTX 40 series, L4 |
| sm_90 | H100 |
| sm_100 | B200 |
| sm_120 | RTX 50 series |

GPU support depends on the model. VieNeu V3 Turbo needs compute capability 8.0 or newer. For a single-GPU source build, see [Build from source](../build.md#cuda).

## Install

```sh
curl -fsSL https://raw.githubusercontent.com/KittenML/multimodal.cpp/main/install.sh | sh
export PATH="${MULTIMODAL_PREFIX:-$HOME/.local}/bin:$PATH"
```

The installer picks CUDA when `nvidia-smi -L` finds a GPU. To choose CUDA explicitly, run this instead.

```sh
curl -fsSL https://raw.githubusercontent.com/KittenML/multimodal.cpp/main/install.sh | sh -s -- --backend cuda
```

## Run

```sh
multimodal run kokoro "Hello" -o hello.wav
```

Choose a GPU with `--device cuda:N`. GPU indices start at zero. If a model's memory estimate exceeds free GPU memory, `run` warns and continues. Try a smaller precision or `--offload auto`. See the [CLI reference](../cli.md).

## Models

These models run on the GPU. The others in the catalog run on the CPU from the same download.

| Kind | Models |
|---|---|
| Speech | BreezeTTS 2, Chatterbox Turbo, Drama3 Small, KittenTTS 0.8 and KittenTTS 2 Mini, Nano and Pico, KittenTTS 2 GGUF, Kokoro, Mithi V1 Flash †, OmniVoice, Qwen3-TTS Base and CustomVoice, Sano, VieNeu V3 Turbo |
| Transcription | Cohere Transcribe 2.0 and 2.0 Nano, IndicConformer 600M, KittenASR Tiny, Small Enhanced and Medium Enhanced, Nemotron 3.5 ASR, Parakeet TDT 0.6B v3, Qwen3-ASR 0.6B, Whisper large-v3-turbo |
| Image | FLUX.3 Image Klein, MiniMax-H3-Image †, Qwen Image 2.1 |
| Video | LTX-2.5, Wan2.2 TI2V-5B |
| Sound classification | AST AudioSet |
| Speaker embedding | WeSpeaker ResNet34-LM |

† Requires [local model setup](../build.md#model-builds). On Linux, KittenTTS 2 GGUF defaults to the `ternary` precision on compute capability 7.5 or newer. Run `multimodal show <model>` for the precisions available on CUDA.

## Benchmarks

Buffered p95 latency at concurrency 1, copied from the [benchmark table](../benchmarks.md). Bold marks the fastest engine in each row.

| Model | Hardware | Multimodal.cpp | Baselines |
|---|---|---|---|
| Kokoro | RTX 4090 · CUDA | **64.0 ms** | audio.cpp 559.6 ms · Official PyTorch 139.0 ms |
| Chatterbox Turbo | RTX 4090 · CUDA | **163.861 ms** | Official PyTorch eager 564.517 ms |
| Chatterbox Turbo | Tesla T4 · CUDA | **527.609 ms** | audio.cpp explicit FP32 1,806.238 ms |
| Qwen3-TTS Base | RTX 4090 · CUDA | **527.1 ms** | audio.cpp 574.8 ms · Official PyTorch 5,844.5 ms |
| Whisper large-v3-turbo | RTX 4090 · CUDA | **65.6 ms** | OpenAI PyTorch 186.7 ms |
| Whisper large-v3-turbo | RTX 4090 · CUDA (Core i7-14700K) | 143.0 ms | audio.cpp **74.4 ms** |
| Parakeet TDT 0.6B v3 | RTX 4090 · CUDA | **46.900 ms** | audio.cpp 59.294 ms · NVIDIA NeMo 93.645 ms |
| IndicConformer 600M | RTX 4090 · CUDA | **38.0 ms** | IndicConformer.cpp 87.9 ms · Official NeMo 48.4 ms |
| FLUX.3 Klein | RTX 5090 · CUDA | **3,334.2 ms** | stable-diffusion.cpp 4,625.1 ms · Official PyTorch (torch.compile) 3,743.2 ms |
| Qwen Image 2.1 | RTX 5090 · CUDA | 5,442.7 ms | stable-diffusion.cpp 5,908.7 ms · Official PyTorch (torch.compile) **5,155.5 ms** |
| MiniMax-H3-Image | RTX 5090 · CUDA | **5,107 ms** (desktop PC) · **3,570 ms** (server) | stable-diffusion.cpp 7,061 ms (desktop PC) · 8,830 ms (server) · Official PyTorch (weights read from disk) 79,250 ms (server) |
| Wan2.2 TI2V-5B | RTX 5090 · CUDA | **11,204 ms** (default weights) · **14,439 ms** (BF16) | stable-diffusion.cpp 17,922 ms (default weights) · Official PyTorch (torch.compile) 22,970 ms (BF16) |
| Wan2.2 TI2V-5B | RTX 4090 · CUDA (BF16) | **18,128.4 ms** | stable-diffusion.cpp 26,540.9 ms · Official PyTorch (torch.compile) 26,711.3 ms |
| LTX-2.5 | RTX 5090 · CUDA | **14,540 ms** · **16,030 ms** (Q8_0, on two PCs) | stable-diffusion.cpp 22,800 ms (Q8_0, first PC) · Official PyTorch (torch.compile, FP8) 23,700 ms (second PC) |
| LTX-2.5 | RTX 4090 · CUDA | **20,820 ms** · **20,210 ms** (Q8_0, on two PCs) | stable-diffusion.cpp 28,390 ms (Q8_0, first PC) · Official PyTorch (torch.compile, BF16) 59,790 ms (second PC) |

Rows labelled `CUDA` in the [benchmark table](../benchmarks.md) cover memory and sustained load as well.
