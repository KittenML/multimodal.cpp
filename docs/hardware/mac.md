# Apple Silicon (Mac)

## What you need

- A Mac with Apple silicon and macOS 15 or later.
- `curl`.

- No driver is needed.
- One download contains Metal and CPU support.
- For a source build, see [Build from source](../build.md#metal).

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
| Speech | BreezeTTS 2, Chatterbox and Chatterbox Multilingual, Chatterbox Turbo, Drama3 Small, KittenTTS 2 GGUF, Kokoro, OmniVoice, Pokka Mini, Qwen3-TTS Base and CustomVoice, ZONOS3-Mini, VoxCPM2 |
| Transcription | Cohere Transcribe 2.0 and 2.0 Nano, IndicConformer 600M, KittenASR Tiny, Small Enhanced and Medium Enhanced, Moonshine Streaming, Nemotron 3.5 ASR, Parakeet TDT 0.6B v3 and Parakeet Ultra, Qwen3-ASR 0.6B, TinyASR, Whisper base, small, large-v3 and large-v3-turbo |
| Speaker diarization | Nemotron 3 Diarization, pyannote Community-1 |
| Speaker embedding | WeSpeaker ResNet34-LM |
| Music | ACE-Step 1.5 Turbo |
| Image | FLUX.2 Klein, FLUX.3 Klein, MOSS-Image SFT, Qwen Image 2.1, Qwen Image 2.1 Turbo, Z-Image Turbo |
| Video | LTX-2.5, Wan2.1 T2V 1.3B, Wan2.2 TI2V-5B |
| Background removal | BiRefNet Lite |
| Upscaling | Real-ESRGAN |
| Sound classification | AST AudioSet |
| Word timestamps | Qwen3-ForcedAligner 0.6B |

These models run on the CPU:

- KittenTTS 0.8 and KittenTTS 2 Mini, Nano and Pico
- IndicConformer NeMo Hindi, Mithi V1 Flash, Sano, VieNeu V3 Turbo and MiniMax-H3-Image †
- Kyutai TTS 1.6B
- Chatterbox Turbo voice cloning
- MOSS-Image SFT (`q4_k` and `q8_0`)

† Requires [local model setup](../build.md#model-builds). Run `multimodal show <model>` for the precisions available on Metal.

| Model | Precisions on Metal |
|---|---|
| FLUX.3 Klein, MOSS-Image SFT, Qwen Image 2.1 | `q8_0` or `q4_k` |
| Z-Image Turbo | Any of its precisions |
| ACE-Step 1.5 Turbo | Defaults to `q8_0` |
| Wan2.2 | Defaults to `q4_k` |
| LTX-2.5 | Runs only as `ltx-2.5:q4_k` |

## Benchmarks

Time to finish one request. Peak memory, real-time users and how we measured are on the [benchmark page](../benchmarks.md).

| Model | Device | Setup | Engine | Time to finish |
|---|---|---|---|---|
| Kokoro | Apple M6 Mac CPU | 32-bit | Multimodal.cpp<br>audio.cpp<br>PyTorch | **651 ms**<br>1.20 s<br>904 ms |
| Kokoro | Apple M6 Mac GPU | 32-bit | Multimodal.cpp<br>audio.cpp<br>PyTorch | **420 ms**<br>666 ms<br>500 ms |
| Chatterbox Turbo | Apple M6 Mac CPU | 8-bit | Multimodal.cpp<br>audio.cpp | **1.01 s**<br>2.44 s |
| Chatterbox Turbo | Apple M6 Mac GPU | 8-bit | Multimodal.cpp<br>audio.cpp | **568 ms**<br>981 ms |
| Chatterbox Turbo | Apple M6 Mac CPU | 32-bit | Multimodal.cpp<br>PyTorch | 2.73 s<br>**2.16 s** |
| Chatterbox Turbo | Apple M6 Mac GPU | 32-bit | Multimodal.cpp<br>PyTorch | **1.16 s**<br>3.06 s |
| Qwen3-TTS Base | Apple M6 Mac CPU | 32-bit | Multimodal.cpp<br>audio.cpp<br>PyTorch | **6.11 s**<br>6.90 s<br>6.45 s |
| Qwen3-TTS Base | Apple M6 Mac GPU | 16-bit | Multimodal.cpp<br>audio.cpp<br>PyTorch | **1.98 s**<br>2.86 s<br>2.82 s |
| Qwen3-TTS CustomVoice | Apple M6 Mac CPU | 32-bit | Multimodal.cpp<br>audio.cpp<br>PyTorch | **5.34 s**<br>6.39 s<br>6.43 s |
| Qwen3-TTS CustomVoice | Apple M6 Mac GPU | 16-bit | Multimodal.cpp<br>audio.cpp<br>PyTorch | 2.47 s<br>**2.40 s**<br>3.09 s |
| Qwen3-TTS 1.7B Base | Apple M6 Mac CPU | 32-bit | Multimodal.cpp<br>audio.cpp<br>PyTorch | **10.7 s**<br>16.5 s<br>12.0 s |
| Qwen3-TTS 1.7B Base | Apple M6 Mac CPU | 16-bit | Multimodal.cpp<br>audio.cpp<br>PyTorch | **6.97 s**<br>39.8 s<br>218 s |
| Qwen3-TTS 1.7B Base | Apple M6 Mac CPU | 8-bit | Multimodal.cpp<br>audio.cpp | **4.03 s**<br>8.38 s |
| Qwen3-TTS 1.7B Base | Apple M6 Mac GPU | 16-bit | Multimodal.cpp<br>audio.cpp<br>PyTorch | **4.22 s**<br>4.94 s<br>– |
| Qwen3-TTS 1.7B Base | Apple M6 Mac GPU | 8-bit | Multimodal.cpp<br>audio.cpp | **2.70 s**<br>3.21 s |
| Qwen3-TTS 1.7B VoiceDesign | Apple M6 Mac CPU | 32-bit | Multimodal.cpp<br>audio.cpp<br>PyTorch | **9.70 s**<br>12.2 s<br>13.7 s |
| Qwen3-TTS 1.7B VoiceDesign | Apple M6 Mac CPU | 16-bit | Multimodal.cpp<br>audio.cpp<br>PyTorch | **6.22 s**<br>36.3 s<br>– |
| Qwen3-TTS 1.7B VoiceDesign | Apple M6 Mac CPU | 8-bit | Multimodal.cpp<br>audio.cpp | **3.44 s**<br>5.87 s |
| Qwen3-TTS 1.7B VoiceDesign | Apple M6 Mac GPU | 16-bit | Multimodal.cpp<br>audio.cpp<br>PyTorch | **4.17 s**<br>5.01 s<br>– |
| Qwen3-TTS 1.7B VoiceDesign | Apple M6 Mac GPU | 8-bit | Multimodal.cpp<br>audio.cpp | **2.51 s**<br>3.15 s |
| BreezeTTS 2 | Apple M4 Mac GPU | 8-bit | Multimodal.cpp<br>audio.cpp | 2.84 s<br>2.84 s |
| BreezeTTS 2 | Apple M6 Mac CPU | 16-bit | Multimodal.cpp<br>audio.cpp<br>PyTorch | **7.98 s**<br>30.5 s<br>10.1 s |
| BreezeTTS 2 | Apple M6 Mac GPU | 16-bit | Multimodal.cpp<br>audio.cpp<br>PyTorch | 6.11 s<br>**5.95 s**<br>13.7 s |
| Sano | Apple M6 Mac CPU | 32-bit | Multimodal.cpp<br>audio.cpp<br>Original Python app | **25.8 ms**<br>108 ms<br>99.7 ms |
| VieNeu V3 Turbo | Apple M6 Mac CPU | 16-bit, BF16 | Multimodal.cpp<br>audio.cpp<br>PyTorch | **474 ms**<br>4.01 s<br>1.16 s |
| VieNeu V3 Turbo | Apple M6 Mac CPU | 8-bit | Multimodal.cpp<br>audio.cpp<br>Original ONNX app | **428 ms**<br>644 ms<br>621 ms |
| Drama3 Small | Apple M6 Mac GPU | 3-bit | Multimodal.cpp<br>audio.cpp | 9.02 s<br>**7.83 s** |
| Drama3 Small | Apple M6 Mac CPU | 3-bit | Multimodal.cpp<br>audio.cpp | **11.3 s**<br>14.7 s |
| OmniVoice | Apple M6 Mac GPU | 8-bit | Multimodal.cpp<br>audio.cpp | 3.70 s<br>**1.93 s** |
| OmniVoice | Apple M6 Mac CPU | 8-bit | Multimodal.cpp<br>audio.cpp<br>PyTorch | 15.6 s<br>15.9 s<br>17.0 s |
| KittenTTS 2 | Apple M6 Mac CPU | mixed (ternary) | Multimodal.cpp<br>audio.cpp<br>PyTorch | **6.49 s**<br>22.7 s<br>35.6 s |
| KittenTTS 2 | Apple M6 Mac GPU | mixed (ternary) | Multimodal.cpp<br>PyTorch | **4.05 s**<br>16.4 s |
| KittenTTS 2 | Apple M6 Mac GPU | 8-bit | Multimodal.cpp<br>audio.cpp | 11.5 s<br>11.4 s |
| KittenTTS 2 | Apple M6 Mac CPU | 8-bit | Multimodal.cpp<br>audio.cpp | 21.9 s<br>**21.3 s** |
| KittenTTS Mini 0.8 | Apple M6 Mac CPU | 32-bit | Multimodal.cpp | 1.07 s |
| KittenTTS Mini 0.8 | Apple M6 Mac CPU | 8-bit | Multimodal.cpp<br>ONNX Runtime | **556 ms**<br>1.02 s |
| KittenTTS Micro 0.8 | Apple M6 Mac CPU | 32-bit | Multimodal.cpp | 577 ms |
| KittenTTS Micro 0.8 | Apple M6 Mac CPU | 8-bit | Multimodal.cpp<br>ONNX Runtime | **330 ms**<br>531 ms |
| KittenTTS Nano 0.8 | Apple M6 Mac CPU | 32-bit | Multimodal.cpp<br>ONNX Runtime | **526 ms**<br>811 ms |
| KittenTTS Nano 0.8 | Apple M6 Mac CPU | 8-bit | Multimodal.cpp<br>ONNX Runtime | **291 ms**<br>572 ms |
| Chatterbox Turbo Clone | Apple M6 Mac CPU | 32-bit | Multimodal.cpp<br>PyTorch | 6.07 s<br>**4.58 s** |
| Whisper large-v3-turbo | Apple M6 Mac CPU | 32-bit, greedy | Multimodal.cpp<br>audio.cpp<br>PyTorch | 2.18 s<br>5.06 s<br>**1.74 s** |
| Whisper large-v3-turbo | Apple M6 Mac GPU | 32-bit, greedy | Multimodal.cpp<br>audio.cpp<br>PyTorch | **556 ms**<br>720 ms<br>889 ms |
| Whisper large-v3-turbo | Apple M6 Mac GPU | 16-bit, greedy | Multimodal.cpp<br>audio.cpp<br>PyTorch | 346 ms<br>561 ms<br>**320 ms** |
| Qwen3-ASR 0.6B | Apple M6 Mac CPU | 32-bit | Multimodal.cpp<br>audio.cpp<br>PyTorch | **1.92 s**<br>5.39 s<br>1.99 s |
| Qwen3-ASR 0.6B | Apple M6 Mac GPU | 32-bit | Multimodal.cpp<br>audio.cpp<br>PyTorch | **1.20 s**<br>1.36 s<br>2.44 s |
| Parakeet TDT 0.6B v3 | Apple M6 Mac CPU | 32-bit | Multimodal.cpp<br>audio.cpp<br>PyTorch | **408 ms**<br>786 ms<br>554 ms |
| Parakeet TDT 0.6B v3 | Apple M6 Mac GPU | 32-bit | Multimodal.cpp<br>audio.cpp<br>PyTorch | **119 ms**<br>125 ms<br>249 ms |
| Nemotron 3.5 ASR | Apple M6 Mac CPU | 32-bit | Multimodal.cpp<br>audio.cpp<br>PyTorch | **385 ms**<br>672 ms<br>423 ms |
| Nemotron 3.5 ASR | Apple M6 Mac CPU | 16-bit, F16 | Multimodal.cpp<br>audio.cpp<br>PyTorch | 749 ms<br>**647 ms**<br>– |
| Nemotron 3.5 ASR | Apple M6 Mac CPU | 8-bit | Multimodal.cpp<br>audio.cpp<br>NeMo-⁠Speech.cpp | 545 ms<br>539 ms<br>590 ms |
| Nemotron 3.5 ASR | Apple M6 Mac GPU | 32-bit | Multimodal.cpp<br>audio.cpp<br>PyTorch | **167 ms**<br>217 ms<br>456 ms |
| Nemotron 3.5 ASR | Apple M6 Mac GPU | 16-bit, F16 | Multimodal.cpp<br>audio.cpp<br>PyTorch | **139 ms**<br>161 ms<br>346 ms |
| Nemotron 3.5 ASR | Apple M6 Mac GPU | 16-bit, BF16 | Multimodal.cpp<br>audio.cpp<br>PyTorch | **140 ms**<br>163 ms<br>347 ms |
| Nemotron 3.5 ASR | Apple M6 Mac GPU | 8-bit | Multimodal.cpp<br>audio.cpp<br>NeMo-⁠Speech.cpp | **134 ms**<br>152 ms<br>175 ms |
| IndicConformer 600M | Apple M6 Mac CPU | 32-bit | Multimodal.cpp<br>IndicConformer.cpp<br>PyTorch | **291 ms**<br>2.48 s<br>618 ms |
| IndicConformer 600M | Apple M6 Mac GPU | 32-bit | Multimodal.cpp<br>IndicConformer.cpp<br>PyTorch | **63.9 ms**<br>139 ms<br>182 ms |
| Cohere Transcribe 2.0 | Apple M6 Mac CPU | 16-bit | Multimodal.cpp<br>audio.cpp<br>PyTorch | **3.20 s**<br>31.1 s<br>18.3 s |
| Cohere Transcribe 2.0 | Apple M6 Mac GPU | 16-bit | Multimodal.cpp<br>audio.cpp<br>PyTorch | **400 ms**<br>473 ms<br>580 ms |
| Cohere Transcribe 2.0 Nano | Apple M6 Mac CPU | 16-bit | Multimodal.cpp<br>audio.cpp<br>PyTorch | **741 ms**<br>5.94 s<br>4.29 s |
| Cohere Transcribe 2.0 Nano | Apple M6 Mac GPU | 16-bit | Multimodal.cpp<br>audio.cpp<br>PyTorch | **178 ms**<br>225 ms<br>288 ms |
| Moonshine Streaming Tiny | Apple M6 Mac CPU | 32-bit | Multimodal.cpp<br>audio.cpp<br>PyTorch | **74.3 ms**<br>99.5 ms<br>134 ms |
| Moonshine Streaming Tiny | Apple M6 Mac GPU | 32-bit | Multimodal.cpp<br>audio.cpp<br>PyTorch | **85.7 ms**<br>101 ms<br>102 ms |
| Moonshine Streaming Small | Apple M6 Mac CPU | 32-bit | Multimodal.cpp<br>audio.cpp<br>PyTorch | **222 ms**<br>300 ms<br>355 ms |
| Moonshine Streaming Small | Apple M6 Mac GPU | 32-bit | Multimodal.cpp<br>audio.cpp<br>PyTorch | **195 ms**<br>221 ms<br>235 ms |
| Moonshine Streaming Medium | Apple M6 Mac CPU | 32-bit | Multimodal.cpp<br>audio.cpp<br>PyTorch | **433 ms**<br>560 ms<br>610 ms |
| Moonshine Streaming Medium | Apple M6 Mac GPU | 32-bit | Multimodal.cpp<br>audio.cpp<br>PyTorch | **336 ms**<br>385 ms<br>403 ms |
| IndicConformer NeMo Hindi | Apple M6 Mac CPU | 32-bit | Multimodal.cpp<br>IndicConformer.cpp<br>PyTorch | **236 ms**<br>2.07 s<br>394 ms |
| KittenASR Tiny | Apple M6 Mac CPU | 16-bit | Multimodal.cpp<br>audio.cpp<br>PyTorch (32-⁠bit)<br>PyTorch (BF16) | **674 ms**<br>5.83 s<br>919 ms<br>6.07 s |
| KittenASR Tiny | Apple M6 Mac CPU | 8-bit | Multimodal.cpp<br>audio.cpp | **382 ms**<br>2.38 s |
| KittenASR Tiny | Apple M6 Mac GPU | 16-bit | Multimodal.cpp<br>audio.cpp<br>PyTorch (32-⁠bit) | **280 ms**<br>421 ms<br>1.23 s |
| KittenASR Tiny | Apple M6 Mac GPU | 8-bit | Multimodal.cpp<br>audio.cpp | **191 ms**<br>344 ms |
| KittenASR Small Enhanced | Apple M6 Mac CPU | 16-bit | Multimodal.cpp<br>audio.cpp<br>PyTorch (32-⁠bit)<br>PyTorch (BF16) | **1.60 s**<br>13.5 s<br>2.36 s<br>12.4 s |
| KittenASR Small Enhanced | Apple M6 Mac CPU | 8-bit | Multimodal.cpp<br>audio.cpp | **850 ms**<br>4.70 s |
| KittenASR Small Enhanced | Apple M6 Mac GPU | 16-bit | Multimodal.cpp<br>audio.cpp<br>PyTorch (32-⁠bit) | **788 ms**<br>1.06 s<br>2.81 s |
| KittenASR Small Enhanced | Apple M6 Mac GPU | 8-bit | Multimodal.cpp<br>audio.cpp | **506 ms**<br>759 ms |
| KittenASR Medium Enhanced | Apple M6 Mac CPU | 16-bit | Multimodal.cpp<br>audio.cpp<br>PyTorch (32-⁠bit)<br>PyTorch (BF16) | **4.30 s**<br>34.9 s<br>5.24 s<br>19.7 s |
| KittenASR Medium Enhanced | Apple M6 Mac CPU | 8-bit | Multimodal.cpp<br>audio.cpp | **1.90 s**<br>7.63 s |
| KittenASR Medium Enhanced | Apple M6 Mac GPU | 16-bit | Multimodal.cpp<br>audio.cpp<br>PyTorch (32-⁠bit) | **2.05 s**<br>2.11 s<br>5.44 s |
| KittenASR Medium Enhanced | Apple M6 Mac GPU | 8-bit | Multimodal.cpp<br>audio.cpp | **1.20 s**<br>1.36 s |
| AST AudioSet | Apple M6 Mac CPU | 32-bit | Multimodal.cpp<br>audio.cpp<br>PyTorch | 178 ms<br>567 ms<br>**172 ms** |
| AST AudioSet | Apple M6 Mac CPU | 16-bit, F16 | Multimodal.cpp<br>audio.cpp<br>PyTorch | **487 ms**<br>584 ms<br>– |
| AST AudioSet | Apple M6 Mac CPU | 8-bit | Multimodal.cpp<br>audio.cpp | **339 ms**<br>538 ms |
| AST AudioSet | Apple M6 Mac GPU | 32-bit | Multimodal.cpp<br>audio.cpp<br>PyTorch | **52.9 ms**<br>78.5 ms<br>76.0 ms |
| AST AudioSet | Apple M6 Mac GPU | 16-bit, F16 | Multimodal.cpp<br>audio.cpp<br>PyTorch | 50.6 ms<br>75.8 ms<br>**34.9 ms** |
| AST AudioSet | Apple M6 Mac GPU | 16-bit, BF16 | Multimodal.cpp<br>audio.cpp<br>PyTorch | 50.1 ms<br>80.2 ms<br>**34.5 ms** |
| AST AudioSet | Apple M6 Mac GPU | 8-bit | Multimodal.cpp<br>audio.cpp | **50.0 ms**<br>77.4 ms |
| AST AudioSet | Apple M5 Mac GPU | 32-bit | Multimodal.cpp<br>audio.cpp (CPU)<br>PyTorch (MPS) | **94.6 ms**<br>6.86 s<br>235.7 ms |
| AST AudioSet | Apple M5 Mac GPU | 16-bit, F16 | Multimodal.cpp<br>audio.cpp (CPU)<br>PyTorch (MPS) | **89.0 ms**<br>3.48 s<br>85.8 ms |
| AST AudioSet | Apple M5 Mac GPU | 16-bit, BF16 | Multimodal.cpp<br>audio.cpp (CPU)<br>PyTorch (MPS) | **72.6 ms**<br>16.76 s<br>68.3 ms |
| AST AudioSet | Apple M5 Mac GPU | 8-bit | Multimodal.cpp<br>audio.cpp (CPU) | **77.9 ms**<br>1.36 s |
| WeSpeaker ResNet34-LM | Apple M6 Mac CPU | 32-bit | Multimodal.cpp<br>audio.cpp<br>PyTorch | **73.0 ms**<br>505 ms<br>136 ms |
| WeSpeaker ResNet34-LM | Apple M6 Mac GPU | 32-bit | Multimodal.cpp<br>audio.cpp<br>PyTorch | **24.6 ms**<br>156 ms<br>59.9 ms |
| Nemotron 3 Diarization | Apple M6 Mac CPU | 60 s, 32-bit | Multimodal.cpp<br>audio.cpp<br>PyTorch | **287 ms**<br>1.29 s<br>319 ms |
| Nemotron 3 Diarization | Apple M6 Mac GPU | 60 s, 32-bit | Multimodal.cpp<br>audio.cpp<br>PyTorch | **69.1 ms**<br>196 ms<br>116 ms |
| Qwen Image 2.1 | Apple M6 Mac CPU | 128x128, 8-bit | Multimodal.cpp<br>stable-⁠diffusion.cpp | **26.5 s**<br>94.0 s |
| Qwen Image 2.1 | Apple M6 Mac CPU | 128x128, 4-bit | Multimodal.cpp<br>stable-⁠diffusion.cpp | **23.5 s**<br>85.2 s |
| Qwen Image 2.1 | Apple M6 Mac GPU | 128x128, 4-bit | Multimodal.cpp<br>stable-⁠diffusion.cpp | 18.4 s<br>**17.4 s** |
| FLUX.3 Klein | Apple M6 Mac CPU | 128x128, 8-bit | Multimodal.cpp<br>stable-⁠diffusion.cpp | **24.9 s**<br>40.5 s |
| FLUX.3 Klein | Apple M6 Mac CPU | 128x128, 4-bit | Multimodal.cpp<br>stable-⁠diffusion.cpp | 120 s<br>**67.8 s** |
| FLUX.3 Klein | Apple M6 Mac GPU | 128x128, 8-bit | Multimodal.cpp<br>stable-⁠diffusion.cpp | **5.63 s**<br>7.03 s |
| FLUX.3 Klein | Apple M6 Mac GPU | 128x128, 4-bit | Multimodal.cpp<br>stable-⁠diffusion.cpp | 4.42 s<br>**2.69 s** |
| Z-Image Turbo | Apple M6 Mac GPU | 512x512, 8-bit | Multimodal.cpp<br>stable-⁠diffusion.cpp<br>PyTorch | **25.6 s**<br>29.2 s<br>34.3 s |
| Z-Image Turbo | Apple M6 Mac CPU | 256x256, 8-bit | Multimodal.cpp<br>stable-⁠diffusion.cpp<br>PyTorch | 50.9 s<br>58.9 s<br>**45.6 s** |
| FLUX.2 Klein | Apple M6 Mac GPU | 512x512, 8-bit | Multimodal.cpp<br>stable-⁠diffusion.cpp<br>PyTorch | **5.67 s**<br>5.86 s<br>25.7 s |
| FLUX.2 Klein | Apple M6 Mac CPU | 256x256, 8-bit | Multimodal.cpp<br>stable-⁠diffusion.cpp<br>PyTorch | **23.3 s**<br>109 s<br>35.6 s |
| Ideogram 4.6 dev | Apple M6 Mac CPU | 256x256, 4-bit | Multimodal.cpp<br>stable-⁠diffusion.cpp | **166 s**<br>385 s |
| Ideogram 4.6 dev | Apple M6 Mac GPU | 512x512, 8-bit Q8_0 | Multimodal.cpp<br>stable-⁠diffusion.cpp | **39.2 s**<br>44.3 s |
| Ideogram 4.6 dev | Apple M6 Mac GPU | 512x512, 4-bit | Multimodal.cpp<br>stable-⁠diffusion.cpp | **26.8 s**<br>31.4 s |
| Ideogram 4.6 dev | Apple M6 Mac GPU | 1024x1024, 4-bit | Multimodal.cpp<br>stable-⁠diffusion.cpp | **137 s**<br>175 s |
| Wan2.2 TI2V-5B | Apple M6 Mac CPU | 512x320, 9 frames, 8-bit | Multimodal.cpp<br>stable-⁠diffusion.cpp | **139 s**<br>248 s |
| Wan2.2 TI2V-5B | Apple M6 Mac CPU | 512x320, 9 frames, 4-bit | Multimodal.cpp<br>stable-⁠diffusion.cpp | **194 s**<br>285 s |
| Wan2.2 TI2V-5B | Apple M6 Mac GPU | 512x320, 9 frames, 8-bit | Multimodal.cpp<br>stable-⁠diffusion.cpp | **34.9 s**<br>125 s |
| Wan2.2 TI2V-5B | Apple M6 Mac GPU | 512x320, 9 frames, 4-bit | Multimodal.cpp<br>stable-⁠diffusion.cpp | **23.0 s**<br>114 s |
| LTX-2.5 | Apple M6 Mac GPU | 768x448, 49 frames, 4-bit | Multimodal.cpp<br>stable-⁠diffusion.cpp | 1,858 s<br>**1,147 s** |
