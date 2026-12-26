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
| Transcription | Cohere Transcribe 2.0 and 2.0 Nano, IndicConformer 600M, KittenASR Tiny, Small Enhanced and Medium Enhanced, Moonshine Streaming, Nemotron 3.5 ASR, Parakeet TDT 0.6B v3, Qwen3-ASR 0.6B, Whisper large-v3-turbo |
| Speaker diarization | Nemotron 3 Diarization |
| Speaker embedding | WeSpeaker ResNet34-LM |
| Image | FLUX.3 Klein, Qwen Image 2.1 |
| Video | LTX-2.5, Wan2.2 TI2V-5B |
| Sound classification | AST AudioSet |

These models run on the CPU: KittenTTS 0.8 and KittenTTS 2 Mini, Nano and Pico, Mithi V1 Flash †, Sano and MiniMax-H3-Image †.

Kyutai TTS 1.6B also runs on the CPU.

† Requires [local model setup](../build.md#model-builds). Run `multimodal show <model>` for the precisions available on Metal. FLUX and Qwen Image use `q8_0` or `q4_k` on Metal, Wan2.2 defaults to `q4_k`, and LTX-2.5 runs only as `ltx-2.5:q4_k` on Metal.

Chatterbox Turbo voice cloning also runs on the CPU.

## Benchmarks

Time to finish one request. Peak memory, real-time users and how we measured are on the [benchmark page](../benchmarks.md).

| Model | Device | Setup | Engine | Time to finish |
|---|---|---|---|---|
| Kokoro | Apple M6 Mac CPU | 32-bit | Multimodal.cpp<br>audio.cpp<br>PyTorch | 1.17 s<br>1.10 s<br>**850 ms** |
| Kokoro | Apple M6 Mac GPU | 32-bit | Multimodal.cpp<br>audio.cpp<br>PyTorch | 1.13 s<br>1.02 s<br>**943 ms** |
| Chatterbox Turbo | Apple M6 Mac CPU | 8-bit | Multimodal.cpp<br>audio.cpp | **1.01 s**<br>2.44 s |
| Chatterbox Turbo | Apple M6 Mac GPU | 8-bit | Multimodal.cpp<br>audio.cpp | **568 ms**<br>981 ms |
| Qwen3-TTS Base | Apple M6 Mac CPU | 32-bit | Multimodal.cpp<br>audio.cpp<br>PyTorch | **6.11 s**<br>6.90 s<br>6.45 s |
| Qwen3-TTS CustomVoice | Apple M6 Mac CPU | 32-bit | Multimodal.cpp<br>audio.cpp<br>PyTorch | **5.34 s**<br>6.39 s<br>6.43 s |
| BreezeTTS 2 | Apple M4 Mac GPU | 8-bit | Multimodal.cpp<br>audio.cpp | 2.84 s<br>2.84 s |
| Whisper large-v3-turbo | Apple M6 Mac CPU | 32-bit | Multimodal.cpp<br>PyTorch | 2.29 s<br>**2.22 s** |
| Whisper large-v3-turbo | Apple M6 Mac GPU | 32-bit | Multimodal.cpp<br>PyTorch | **937 ms**<br>1.24 s |
| Whisper large-v3-turbo | Apple M6 Mac GPU | 16-bit | Multimodal.cpp<br>audio.cpp | 870 ms<br>**785 ms** |
| Qwen3-ASR 0.6B | Apple M6 Mac CPU | 32-bit | Multimodal.cpp<br>audio.cpp<br>PyTorch | **1.92 s**<br>5.39 s<br>1.99 s |
| Qwen3-ASR 0.6B | Apple M6 Mac GPU | 32-bit | Multimodal.cpp<br>audio.cpp<br>PyTorch | **1.20 s**<br>1.36 s<br>2.44 s |
| Parakeet TDT 0.6B v3 | Apple M6 Mac CPU | 32-bit | Multimodal.cpp<br>audio.cpp<br>PyTorch | **389 ms**<br>1.52 s<br>584 ms |
| Parakeet TDT 0.6B v3 | Apple M6 Mac GPU | 32-bit | Multimodal.cpp<br>audio.cpp | 131 ms<br>**125 ms** |
| Nemotron 3.5 ASR | Apple M6 Mac CPU | 32-bit | Multimodal.cpp<br>audio.cpp<br>PyTorch | **385 ms**<br>672 ms<br>423 ms |
| Nemotron 3.5 ASR | Apple M6 Mac CPU | 16-bit, F16 | Multimodal.cpp<br>audio.cpp<br>PyTorch | 749 ms<br>**647 ms**<br>– |
| Nemotron 3.5 ASR | Apple M6 Mac CPU | 8-bit | Multimodal.cpp<br>audio.cpp<br>NeMo-⁠Speech.cpp | 545 ms<br>539 ms<br>590 ms |
| Nemotron 3.5 ASR | Apple M6 Mac GPU | 32-bit | Multimodal.cpp<br>audio.cpp<br>PyTorch | **167 ms**<br>217 ms<br>456 ms |
| Nemotron 3.5 ASR | Apple M6 Mac GPU | 16-bit, F16 | Multimodal.cpp<br>audio.cpp<br>PyTorch | **139 ms**<br>161 ms<br>346 ms |
| Nemotron 3.5 ASR | Apple M6 Mac GPU | 16-bit, BF16 | Multimodal.cpp<br>audio.cpp<br>PyTorch | **140 ms**<br>163 ms<br>347 ms |
| Nemotron 3.5 ASR | Apple M6 Mac GPU | 8-bit | Multimodal.cpp<br>audio.cpp<br>NeMo-⁠Speech.cpp | **134 ms**<br>152 ms<br>175 ms |
| IndicConformer 600M | Apple M6 Mac CPU | 32-bit | Multimodal.cpp<br>IndicConformer.cpp<br>PyTorch | **291 ms**<br>2.48 s<br>618 ms |
| IndicConformer 600M | Apple M6 Mac GPU | 32-bit | Multimodal.cpp<br>IndicConformer.cpp<br>PyTorch | **63.9 ms**<br>139 ms<br>182 ms |
| Cohere Transcribe 2.0 | Apple M6 Mac CPU | 16-bit | Multimodal.cpp<br>audio.cpp<br>PyTorch | **3.15 s**<br>31.1 s<br>– |
| Cohere Transcribe 2.0 | Apple M6 Mac GPU | 16-bit | Multimodal.cpp<br>audio.cpp<br>PyTorch | **400 ms**<br>473 ms<br>580 ms |
| Cohere Transcribe 2.0 Nano | Apple M6 Mac CPU | 16-bit | Multimodal.cpp<br>audio.cpp<br>PyTorch | **726 ms**<br>5.94 s<br>– |
| Cohere Transcribe 2.0 Nano | Apple M6 Mac GPU | 16-bit | Multimodal.cpp<br>audio.cpp<br>PyTorch | **178 ms**<br>225 ms<br>288 ms |
| AST AudioSet | Apple M6 Mac CPU | 32-bit | Multimodal.cpp<br>audio.cpp<br>PyTorch | 178 ms<br>567 ms<br>**172 ms** |
| AST AudioSet | Apple M6 Mac CPU | 16-bit, F16 | Multimodal.cpp<br>audio.cpp<br>PyTorch | **487 ms**<br>584 ms<br>– |
| AST AudioSet | Apple M6 Mac CPU | 8-bit | Multimodal.cpp<br>audio.cpp | **339 ms**<br>538 ms |
| AST AudioSet | Apple M6 Mac GPU | 32-bit | Multimodal.cpp<br>audio.cpp<br>PyTorch | **50.5 ms**<br>72.7 ms<br>144 ms |
| AST AudioSet | Apple M6 Mac GPU | 16-bit, F16 | Multimodal.cpp<br>audio.cpp<br>PyTorch | **48.2 ms**<br>71.0 ms<br>96.0 ms |
| AST AudioSet | Apple M6 Mac GPU | 16-bit, BF16 | Multimodal.cpp<br>audio.cpp<br>PyTorch | **48.5 ms**<br>72.5 ms<br>96.2 ms |
| AST AudioSet | Apple M6 Mac GPU | 8-bit | Multimodal.cpp<br>audio.cpp | **48.0 ms**<br>71.6 ms |
| Qwen Image 2.1 | Apple M6 Mac CPU | 128x128, 8-bit | Multimodal.cpp<br>stable-⁠diffusion.cpp | **26.5 s**<br>94.0 s |
| Qwen Image 2.1 | Apple M6 Mac CPU | 128x128, 4-bit | Multimodal.cpp<br>stable-⁠diffusion.cpp | **23.5 s**<br>85.2 s |
| Qwen Image 2.1 | Apple M6 Mac GPU | 128x128, 4-bit | Multimodal.cpp<br>stable-⁠diffusion.cpp | 18.4 s<br>**17.4 s** |
| FLUX.3 Klein | Apple M6 Mac CPU | 128x128, 8-bit | Multimodal.cpp<br>stable-⁠diffusion.cpp | 122 s<br>**61.0 s** |
| FLUX.3 Klein | Apple M6 Mac CPU | 128x128, 4-bit | Multimodal.cpp<br>stable-⁠diffusion.cpp | 120 s<br>**67.8 s** |
| FLUX.3 Klein | Apple M6 Mac GPU | 128x128, 8-bit | Multimodal.cpp<br>stable-⁠diffusion.cpp | **5.63 s**<br>7.03 s |
| FLUX.3 Klein | Apple M6 Mac GPU | 128x128, 4-bit | Multimodal.cpp<br>stable-⁠diffusion.cpp | 4.42 s<br>**2.69 s** |
| Wan2.2 TI2V-5B | Apple M6 Mac CPU | 512x320, 9 frames, 8-bit | Multimodal.cpp<br>stable-⁠diffusion.cpp | **139 s**<br>248 s |
| Wan2.2 TI2V-5B | Apple M6 Mac CPU | 512x320, 9 frames, 4-bit | Multimodal.cpp<br>stable-⁠diffusion.cpp | **194 s**<br>285 s |
| Wan2.2 TI2V-5B | Apple M6 Mac GPU | 512x320, 9 frames, 8-bit | Multimodal.cpp<br>stable-⁠diffusion.cpp | **34.9 s**<br>125 s |
| Wan2.2 TI2V-5B | Apple M6 Mac GPU | 512x320, 9 frames, 4-bit | Multimodal.cpp<br>stable-⁠diffusion.cpp | **23.0 s**<br>114 s |
| LTX-2.5 | Apple M6 Mac GPU | 768x448, 49 frames, 4-bit | Multimodal.cpp<br>stable-⁠diffusion.cpp | 1,858 s<br>**1,147 s** |
