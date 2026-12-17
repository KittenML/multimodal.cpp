# Apple Silicon (Mac)

## What you need

- A Mac with Apple silicon and macOS 15 or later.
- `curl`.

No driver is needed. One download contains Metal and CPU support. For a source build, see [Build from source](../build.md#metal).

## Install

```sh
curl -fsSL https://raw.githubusercontent.com/KittenML/multimodal.cpp/main/install.sh | sh
export PATH="${MULTIMODAL_PREFIX:-$HOME/.local}/bin:$PATH"
```

## Run

```sh
multimodal run kokoro "Hello" -o hello.wav
```

Choose the GPU with `--device metal` or the CPU with `--device cpu`. See the [CLI reference](../cli.md).

## Models

These models run on Metal.

| Kind | Models |
|---|---|
| Speech | BreezeTTS 2, Chatterbox Turbo, Drama3 Small, KittenTTS 2 GGUF, Kokoro, OmniVoice, Qwen3-TTS Base and CustomVoice |
| Transcription | Cohere Transcribe 2.0 and 2.0 Nano, IndicConformer 600M, KittenASR Tiny, Small Enhanced and Medium Enhanced, Parakeet TDT 0.6B v3, Qwen3-ASR 0.6B, Whisper large-v3-turbo |
| Image | FLUX.3 Image Klein, Qwen Image 2.1 |
| Video | LTX-2.5, Wan2.2 TI2V-5B |

These models run on the CPU: KittenTTS 0.8 and KittenTTS 2 Mini, Nano and Pico, Mithi V1 Flash †, Sano and MiniMax-H3-Image †.

† Requires [local model setup](../build.md#model-builds). Run `multimodal show <model>` for the precisions available on Metal. FLUX and Qwen Image use `q8_0` or `q4_k` on Metal, Wan2.2 defaults to `q4_k`, and LTX-2.5 runs only as `ltx-2.5:q4_k` on Metal.

## Benchmarks

Buffered p95 latency at concurrency 1, copied from the [benchmark table](../benchmarks.md). Bold marks the fastest engine in each row.

| Model | Hardware | Multimodal.cpp | Baselines |
|---|---|---|---|
| Kokoro | Apple M6 · CPU | **802.0 ms** | audio.cpp 1,321.8 ms · Official PyTorch 939.5 ms |
| Kokoro | Apple M6 · Metal | 1,048.0 ms (shared runtime, eSpeak G2P) | audio.cpp (shared runtime) **1,022.1 ms** |
| Kokoro | Apple M6 · Metal | 1,125.2 ms (opt-in F32-exact, Misaki phonemes) | Official PyTorch (MPS) **943.1 ms** |
| Qwen3-TTS Base | Apple M6 · Metal | **1,328.5 ms** (opt-in F32-exact) | audio.cpp (baseline default precision) 2,403.5 ms |
| Parakeet TDT 0.6B v3 | Apple M6 · CPU | **388.8 ms** | audio.cpp 1,517.2 ms · Official PyTorch 584.4 ms |
| Parakeet TDT 0.6B v3 | Apple M6 · Metal | 131.3 ms (baseline default precision) | audio.cpp (baseline default precision) **125.0 ms** |
| Parakeet TDT 0.6B v3 | Apple M6 · Metal | 159.5 ms (F32-exact) | audio.cpp (baseline default precision) **125.0 ms** · NVIDIA NeMo (broken quality, stalled) >120,000 ms |
| IndicConformer 600M | Apple M6 · Metal | **63.883 ms** | IndicConformer.cpp 138.803 ms · Official NeMo 182.023 ms |
| Whisper large-v3-turbo | Apple M6 · CPU | 2,285.2 ms | OpenAI PyTorch **2,223.6 ms** |
| Whisper large-v3-turbo | Apple M6 · CPU | **2,998.0 ms** (deployment, stock-aligned) | audio.cpp (deployment) 14,595.9 ms |
| Whisper large-v3-turbo | Apple M6 · Metal | **603.6 ms** (baseline default precision) | audio.cpp (baseline default precision) 629.2 ms |
| Whisper large-v3-turbo | Apple M6 · Metal | **936.7 ms** (F32-exact) | OpenAI PyTorch 1,240.7 ms |
| FLUX.3 Klein | Apple M6 · Metal (Q4_K) | **4.72 s** (Q4_K) | stable-diffusion.cpp (baseline default precision, Q4_K) 27.89 s |
| Wan2.2 TI2V-5B | Apple M6 · Metal | **23.11 s** (Q4_K_S) | stable-diffusion.cpp (baseline default precision, Q4_K_S) 330.60 s |

Rows labelled `Apple M6` and `Apple M4` in the [benchmark table](../benchmarks.md) cover memory and sustained load as well.
