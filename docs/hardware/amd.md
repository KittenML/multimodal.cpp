# AMD (ROCm)

## What you need

- Linux x86-64 with a compatible AMDGPU driver. Your user must be able to access `/dev/kfd`.
- `curl`.

The ROCm download is built with ROCm 7.2.4 and includes the ROCm runtime libraries and CPU support. It targets these GPU architectures. Run `rocminfo` to see your GPU's `gfx` target.

| Target | Example GPUs |
|---|---|
| gfx1030 | RX 6800, RX 6900 |
| gfx1100, gfx1101, gfx1102 | RX 7900, RX 7800 and RX 7700, RX 7600 |
| gfx1150, gfx1151 | Ryzen AI 300 and Ryzen AI Max integrated graphics |
| gfx1200, gfx1201 | RX 9060, RX 9070 |
| gfx942 | Instinct MI300 |
| gfx950 | Instinct MI350 |

GPU support depends on the model. For a single-GPU source build, see [Build from source](../build.md#rocm--hip).

## Install

```sh
curl -fsSL https://raw.githubusercontent.com/KittenML/multimodal.cpp/main/install.sh | sh
export PATH="${MULTIMODAL_PREFIX:-$HOME/.local}/bin:$PATH"
```

The installer picks ROCm when it finds an AMD GPU and `/dev/kfd`. To choose ROCm explicitly, run this instead.

```sh
curl -fsSL https://raw.githubusercontent.com/KittenML/multimodal.cpp/main/install.sh | sh -s -- --backend rocm
```

### WSL2

Install the compatible Windows driver and ROCDXG. [ROCm on WSL2](https://rocm.docs.amd.com/projects/radeon-ryzen/en/latest/docs/install/installrad/wsl/howto_wsl.html) Then set `HSA_ENABLE_DXG_DETECTION=1` and pass `--backend rocm` to the installer.

```sh
export HSA_ENABLE_DXG_DETECTION=1
curl -fsSL https://raw.githubusercontent.com/KittenML/multimodal.cpp/main/install.sh | sh -s -- --backend rocm
```

## Run

```sh
multimodal run kokoro "Hello" -o hello.wav
```

Choose a GPU with `--device rocm:N`. GPU indices start at zero. If a model's memory estimate exceeds free GPU memory, `run` warns and continues. Try a smaller precision or `--offload auto`. See the [CLI reference](../cli.md).

## Models

These models run on the GPU. The others in the catalog run on the CPU from the same download.

| Kind | Models |
|---|---|
| Speech | BreezeTTS 2, Chatterbox Turbo, Drama3 Small, KittenTTS 2 GGUF, Kokoro, Mithi V1 Flash †, OmniVoice, Qwen3-TTS Base and CustomVoice, Sano, VieNeu V3 Turbo |
| Transcription | Cohere Transcribe 2.0 and 2.0 Nano, IndicConformer 600M, KittenASR Tiny, Small Enhanced and Medium Enhanced, Parakeet TDT 0.6B v3, Qwen3-ASR 0.6B, Whisper large-v3-turbo |
| Image | FLUX.3 Image Klein, MiniMax-H3-Image †, Qwen Image 2.1 |
| Video | LTX-2.5, Wan2.2 TI2V-5B |

† Requires [local model setup](../build.md#model-builds). On the GPU, VieNeu V3 Turbo needs gfx1100, gfx1101, gfx1102, gfx1150, gfx1151, gfx1200 or gfx1201. KittenTTS 2 GGUF defaults to the `ternary` precision on gfx1100, gfx1101, gfx1102, gfx1200 and gfx1201. Run `multimodal show <model>` for the precisions available on ROCm.

## Benchmarks

Buffered p95 latency at concurrency 1, copied from the [benchmark table](../benchmarks.md). Bold marks the fastest engine in each row.

| Model | Hardware | Multimodal.cpp | Baselines |
|---|---|---|---|
| Kokoro | RX 7900 XTX · ROCm | **102.2 ms** | audio.cpp 941.5 ms · Official PyTorch (torch.compile) 333.4 ms |
| Qwen3-TTS Base | RX 7900 XTX · ROCm | **743.6 ms** | audio.cpp 980.9 ms · Official PyTorch 2,897.7 ms |
| Whisper large-v3-turbo | RX 7900 XTX · ROCm | **298.9 ms** | CTranslate2 618.3 ms · OpenAI PyTorch 535.0 ms |
| Qwen3-ASR 0.6B | RX 7900 XTX · ROCm | **408.5 ms** | audio.cpp 776.9 ms · Official PyTorch 1,217.5 ms |
| IndicConformer 600M | RX 7900 XTX · ROCm | **57.68 ms** | IndicConformer.cpp 124.68 ms · Official NeMo 443.20 ms |
| FLUX.3 Klein | RX 7900 XTX · ROCm | **10,171 ms** | stable-diffusion.cpp 13,847 ms · Official PyTorch (torch.compile) 13,120 ms |
| Qwen Image 2.1 | RX 7900 XTX · ROCm | 17,901 ms | stable-diffusion.cpp 33,387 ms · Official PyTorch (torch.compile) **17,594 ms** |
| Wan2.2 TI2V-5B | RX 7900 XTX · ROCm | **40,040 ms** (default weights) · **41,960 ms** (BF16) | stable-diffusion.cpp 68,360 ms (default weights) · Official PyTorch (torch.compile) 57,630 ms (BF16) |
| LTX-2.5 | Instinct MI350X · ROCm (EPYC 9755) | **14,686.3 ms** | stable-diffusion.cpp 32,178.2 ms |
| LTX-2.5 | Instinct MI350X · ROCm (EPYC 9755) | 20,062.7 ms (BF16 activations and attention) | Official PyTorch (baseline default precision) **11,684.1 ms** |

Rows labelled `ROCm` in the [benchmark table](../benchmarks.md) cover memory and sustained load as well.
