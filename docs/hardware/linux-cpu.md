# Linux CPU

## What you need

- 64-bit Linux on x86-64 with AVX2, or on ARM64 (NEON).
- glibc 2.36 or newer: Debian 12, Raspberry Pi OS 12, Ubuntu 24.04 or later.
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

- The first run downloads Kokoro.
- Set threads with `--threads N`.
- See the [CLI reference](../cli.md) and the [HTTP API](../server.md).

## Models

On x86-64, every catalog model runs on the CPU. On ARM, some models need more:

| CPU | Models |
|---|---|
| Raspberry Pi 4 (Armv8.0) | Runs Kokoro, KittenTTS 0.8 and KittenTTS 2 Mini, Nano and Pico |
| Raspberry Pi 5, or another Armv8.2 CPU with dot-product and FP16 | Needed for KittenTTS 2 (GGUF), Chatterbox Turbo and Turbo cloning, OmniVoice, BreezeTTS 2, Drama3, Parakeet and Qwen3-ASR |
| Armv8.2 CPU with dot-product | Needed for VieNeu V3 Turbo |

`multimodal` checks the packaged runner's requirements before downloading weights.

| Kind | Models |
|---|---|
| Speech | BreezeTTS 2, Chatterbox Turbo, Drama3 Small, KittenTTS 0.8 and 2, Kokoro, Kyutai TTS, Mithi V1 Flash, OmniVoice, Qwen3-TTS Base and CustomVoice, Sano, VieNeu V3 Turbo |
| Transcription | Cohere Transcribe 2.0 and 2.0 Nano, IndicConformer 600M, KittenASR Tiny, Small Enhanced and Medium Enhanced, Moonshine Streaming Tiny, Small and Medium, Nemotron 3.5 ASR, Parakeet TDT 0.6B v3, Qwen3-ASR 0.6B, Whisper large-v3-turbo |
| Diarization | Nemotron 3 Diarization |
| Image | FLUX.2 Klein, FLUX.3 Klein, Ideogram 4.6 dev, MiniMax-H3-Image †, Qwen Image 2.1, Qwen Image 2.1 Turbo, Z-Image Turbo |
| Video | LTX-2.5, Wan2.1 T2V 1.3B, Wan2.2 TI2V-5B |
| Sound classification | AST AudioSet |
| Speaker embedding | WeSpeaker ResNet34-LM |

† Requires [local model setup](../build.md#model-builds). Run `multimodal list --all` for model IDs and `multimodal show <model>` for precisions.

## Benchmarks

Time to finish one request. Peak memory, real-time users and how we measured are on the [benchmark page](../benchmarks.md).

| Model | Device | Setup | Engine | Time to finish |
|---|---|---|---|---|
| Kokoro | Ryzen 5 3600 CPU | 32-bit | Multimodal.cpp<br>audio.cpp<br>PyTorch | **2.42 s**<br>6.58 s<br>5.52 s |
| Chatterbox Turbo | Ryzen 5 3600 CPU | 32-bit | Multimodal.cpp<br>audio.cpp<br>PyTorch | **4.26 s**<br>8.24 s<br>8.16 s |
| Qwen3-TTS Base | Ryzen 9 9950X CPU | 16-bit | Multimodal.cpp<br>audio.cpp<br>PyTorch | **5.62 s**<br>8.03 s<br>9.15 s |
| Qwen3-TTS Base | Ryzen 9 9950X CPU | 8-bit | Multimodal.cpp<br>audio.cpp | **2.82 s**<br>4.35 s |
| Qwen3-TTS Base | Ryzen 5 3600X CPU | 16-bit | Multimodal.cpp<br>audio.cpp | **11.8 s**<br>19.6 s |
| Qwen3-TTS CustomVoice | Ryzen 9 9950X CPU | 16-bit | Multimodal.cpp<br>audio.cpp<br>PyTorch | **3.63 s**<br>7.59 s<br>8.59 s |
| Qwen3-TTS CustomVoice | Ryzen 9 9950X CPU | 8-bit | Multimodal.cpp<br>audio.cpp | **2.87 s**<br>3.94 s |
| Qwen3-TTS 1.7B Base | Ryzen 9 7900X CPU | 32-bit | Multimodal.cpp<br>audio.cpp<br>PyTorch | **18.3 s**<br>20.4 s<br>42.7 s |
| Qwen3-TTS 1.7B Base | Ryzen 9 7900X CPU | 16-bit | Multimodal.cpp<br>audio.cpp<br>PyTorch | **8.83 s**<br>12.6 s<br>14.4 s |
| Qwen3-TTS 1.7B Base | Ryzen 9 7900X CPU | 8-bit | Multimodal.cpp<br>audio.cpp | **5.29 s**<br>9.28 s |
| Qwen3-TTS 1.7B VoiceDesign | Ryzen 9 7900X CPU | 32-bit | Multimodal.cpp<br>audio.cpp<br>PyTorch | 19.2 s<br>**18.0 s**<br>50.2 s |
| Qwen3-TTS 1.7B VoiceDesign | Ryzen 9 7900X CPU | 16-bit | Multimodal.cpp<br>audio.cpp<br>PyTorch | 9.72 s<br>9.89 s<br>16.0 s |
| Qwen3-TTS 1.7B VoiceDesign | Ryzen 9 7900X CPU | 8-bit | Multimodal.cpp<br>audio.cpp | **4.50 s**<br>6.39 s |
| BreezeTTS 2 | EPYC 7713 CPU | 32-bit | Multimodal.cpp<br>Breeze.cpp<br>PyTorch | 29.3 s<br>28.9 s<br>48.3 s |
| Sano | Ryzen 7 7700X CPU | 32-bit | Multimodal.cpp<br>audio.cpp<br>Original Python app | **28.4 ms**<br>345 ms<br>194 ms |
| VieNeu V3 Turbo | Ryzen 7 7700X CPU | 16-bit, BF16 | Multimodal.cpp<br>audio.cpp<br>PyTorch | **666 ms**<br>923 ms<br>3.94 s |
| VieNeu V3 Turbo | Ryzen 7 7700X CPU | 8-bit | Multimodal.cpp<br>audio.cpp<br>Original ONNX app | **655 ms**<br>765 ms<br>2.43 s |
| Drama3 Small | Ryzen 7 7700X CPU | 3-bit | Multimodal.cpp<br>audio.cpp | **18.9 s**<br>19.8 s |
| OmniVoice | Ryzen 7 7700X CPU | 8-bit | Multimodal.cpp<br>audio.cpp<br>PyTorch | 16.7 s<br>17.0 s<br>**5.62 s** |
| KittenTTS 2 | Ryzen 9 7950X3D CPU | mixed (ternary) | Multimodal.cpp<br>audio.cpp<br>PyTorch | **8.55 s**<br>20.3 s<br>48.8 s |
| KittenTTS 2 | Ryzen 9 7950X3D CPU | 8-bit | Multimodal.cpp<br>audio.cpp | **29.3 s**<br>30.4 s |
| KittenTTS 2 Mini | Ryzen 9 7950X3D CPU | 32-bit | Multimodal.cpp<br>audio.cpp<br>PyTorch | **678 ms**<br>3.00 s<br>2.13 s |
| KittenTTS 2 Mini | Ryzen 9 7950X3D CPU | 8-bit | Multimodal.cpp<br>audio.cpp<br>ONNX Runtime | **680 ms**<br>2.98 s<br>2.78 s |
| KittenTTS 2 Mini | Ryzen 9 7950X3D CPU | 4-bit | Multimodal.cpp<br>ONNX Runtime | **679 ms**<br>3.03 s |
| KittenTTS 2 Nano | Ryzen 9 7950X3D CPU | 32-bit | Multimodal.cpp<br>PyTorch | **190 ms**<br>612 ms |
| KittenTTS 2 Nano | Ryzen 9 7950X3D CPU | 8-bit | Multimodal.cpp<br>ONNX Runtime | **190 ms**<br>900 ms |
| KittenTTS 2 Nano | Ryzen 9 7950X3D CPU | 4-bit | Multimodal.cpp<br>ONNX Runtime | **189 ms**<br>741 ms |
| KittenTTS 2 Pico | Ryzen 9 7950X3D CPU | 32-bit | Multimodal.cpp<br>PyTorch | **109 ms**<br>374 ms |
| KittenTTS 2 Pico | Ryzen 9 7950X3D CPU | 8-bit | Multimodal.cpp<br>ONNX Runtime | **111 ms**<br>555 ms |
| KittenTTS 2 Pico | Ryzen 9 7950X3D CPU | 4-bit | Multimodal.cpp<br>ONNX Runtime | **110 ms**<br>504 ms |
| KittenTTS Mini 0.8 | Ryzen 9 7950X3D CPU | 32-bit | Multimodal.cpp<br>audio.cpp<br>ONNX Runtime | **822 ms**<br>2.14 s<br>2.22 s |
| KittenTTS Mini 0.8 | Ryzen 9 7950X3D CPU | 8-bit | Multimodal.cpp<br>audio.cpp<br>ONNX Runtime | **661 ms**<br>2.13 s<br>2.24 s |
| KittenTTS Micro 0.8 | Ryzen 9 7950X3D CPU | 32-bit | Multimodal.cpp<br>ONNX Runtime | **407 ms**<br>1.34 s |
| KittenTTS Micro 0.8 | Ryzen 9 7950X3D CPU | 8-bit | Multimodal.cpp<br>ONNX Runtime | **391 ms**<br>1.38 s |
| KittenTTS Nano 0.8 | Ryzen 9 7950X3D CPU | 32-bit | Multimodal.cpp<br>ONNX Runtime | **374 ms**<br>1.21 s |
| KittenTTS Nano 0.8 | Ryzen 9 7950X3D CPU | 8-bit | Multimodal.cpp<br>ONNX Runtime | **375 ms**<br>1.41 s |
| Kyutai TTS 1.6B | Ryzen 9 7950X3D CPU | 16-bit | Multimodal.cpp<br>PyTorch | **28.2 s**<br>47.1 s |
| Mithi V1 Flash | Ryzen 9 7950X3D CPU | 32-bit | Multimodal.cpp<br>PyTorch | **1.30 s**<br>4.80 s |
| Chatterbox Turbo Clone | Ryzen 9 5950X CPU | 32-bit | Multimodal.cpp<br>PyTorch | **11.6 s**<br>11.9 s |
| Whisper large-v3-turbo | Ryzen 9 9950X CPU | 32-bit, greedy | Multimodal.cpp<br>audio.cpp<br>CTranslate2<br>PyTorch | **2.20 s**<br>3.11 s<br>2.44 s<br>2.57 s |
| Whisper large-v3-turbo | Ryzen 9 9950X CPU | 16-bit, greedy | Multimodal.cpp<br>audio.cpp<br>PyTorch | 1.28 s<br>2.41 s<br>**1.18 s** |
| Whisper large-v3-turbo | Ryzen 9 9950X CPU | 8-bit, greedy | Multimodal.cpp<br>audio.cpp<br>CTranslate2 | 1.95 s<br>1.91 s<br>**1.65 s** |
| Qwen3-ASR 0.6B | Ryzen 5 3600 CPU | 32-bit | Multimodal.cpp<br>audio.cpp<br>PyTorch | **6.59 s**<br>6.99 s<br>9.33 s |
| Parakeet TDT 0.6B v3 | Ryzen 5 3600 CPU | 32-bit | Multimodal.cpp<br>audio.cpp<br>PyTorch | **1.17 s**<br>1.64 s<br>1.64 s |
| Nemotron 3.5 ASR | Ryzen 9 9950X CPU | 8-bit | Multimodal.cpp<br>audio.cpp<br>NeMo-⁠Speech.cpp | **306 ms**<br>499 ms<br>681 ms |
| Nemotron 3.5 ASR | EPYC 9V74 CPU | 32-bit | Multimodal.cpp<br>audio.cpp<br>PyTorch | **693 ms**<br>1.47 s<br>1.59 s |
| Nemotron 3.5 ASR | Ryzen 9 7950X3D CPU | 16-bit, F16 | Multimodal.cpp<br>audio.cpp | **402 ms**<br>1.06 s |
| IndicConformer 600M | Ryzen 5 3600 CPU | 32-bit | Multimodal.cpp<br>IndicConformer.cpp<br>PyTorch | **670 ms**<br>1.73 s<br>1.02 s |
| Cohere Transcribe 2.0 | Ryzen 9 7950X CPU | 16-bit | Multimodal.cpp<br>audio.cpp<br>PyTorch | **1.30 s**<br>2.44 s<br>1.64 s |
| Cohere Transcribe 2.0 Nano | Ryzen 9 7950X CPU | 16-bit | Multimodal.cpp<br>audio.cpp<br>PyTorch | **484 ms**<br>830 ms<br>717 ms |
| Moonshine Streaming Tiny | EPYC 9654 CPU | 32-bit | Multimodal.cpp<br>audio.cpp<br>PyTorch | **146 ms**<br>1.02 s<br>808 ms |
| Moonshine Streaming Tiny | EPYC 9654 CPU | 16-bit, F16 | Multimodal.cpp<br>audio.cpp<br>PyTorch | **129 ms**<br>488 ms<br>2.02 s |
| Moonshine Streaming Tiny | EPYC 9654 CPU | 16-bit, BF16 | Multimodal.cpp<br>PyTorch | **149 ms**<br>466 ms |
| Moonshine Streaming Tiny | EPYC 9654 CPU | 8-bit | Multimodal.cpp<br>audio.cpp<br>Original ONNX app | **154 ms**<br>757 ms<br>710 ms |
| Moonshine Streaming Small | EPYC 9654 CPU | 32-bit | Multimodal.cpp<br>audio.cpp<br>PyTorch | **636 ms**<br>2.74 s<br>2.37 s |
| Moonshine Streaming Small | EPYC 9654 CPU | 16-bit, F16 | Multimodal.cpp<br>audio.cpp<br>PyTorch | **521 ms**<br>1.78 s<br>8.76 s |
| Moonshine Streaming Small | EPYC 9654 CPU | 16-bit, BF16 | Multimodal.cpp<br>PyTorch | **595 ms**<br>1.22 s |
| Moonshine Streaming Small | EPYC 9654 CPU | 8-bit | Multimodal.cpp<br>audio.cpp<br>Original ONNX app | **546 ms**<br>2.14 s<br>2.26 s |
| Moonshine Streaming Medium | EPYC 9654 CPU | 32-bit | Multimodal.cpp<br>audio.cpp<br>PyTorch | **1.03 s**<br>1.71 s<br>3.48 s |
| Moonshine Streaming Medium | EPYC 9654 CPU | 16-bit, F16 | Multimodal.cpp<br>audio.cpp<br>PyTorch | **776 ms**<br>2.24 s<br>15.2 s |
| Moonshine Streaming Medium | EPYC 9654 CPU | 16-bit, BF16 | Multimodal.cpp<br>PyTorch | **831 ms**<br>1.81 s |
| Moonshine Streaming Medium | EPYC 9654 CPU | 8-bit | Multimodal.cpp<br>audio.cpp<br>Original ONNX app | **973 ms**<br>1.14 s<br>3.41 s |
| IndicConformer NeMo Hindi | Ryzen 9 5950X CPU | 32-bit | Multimodal.cpp<br>IndicConformer.cpp<br>PyTorch | **437 ms**<br>1.27 s<br>520 ms |
| KittenASR Tiny | Ryzen 9 5950X CPU | 16-bit | Multimodal.cpp<br>audio.cpp<br>PyTorch | **1.06 s**<br>2.37 s<br>3.36 s |
| KittenASR Tiny | Ryzen 9 5950X CPU | 8-bit | Multimodal.cpp<br>audio.cpp | **738 ms**<br>1.88 s |
| KittenASR Small Enhanced | Ryzen 9 5950X CPU | 16-bit | Multimodal.cpp<br>audio.cpp<br>PyTorch | **3.01 s**<br>5.31 s<br>7.60 s |
| KittenASR Small Enhanced | Ryzen 9 5950X CPU | 8-bit | Multimodal.cpp<br>audio.cpp | **1.84 s**<br>3.87 s |
| KittenASR Medium Enhanced | Ryzen 9 5950X CPU | 16-bit | Multimodal.cpp<br>audio.cpp<br>PyTorch | **8.18 s**<br>10.9 s<br>14.4 s |
| KittenASR Medium Enhanced | Ryzen 9 5950X CPU | 8-bit | Multimodal.cpp<br>audio.cpp | **4.47 s**<br>6.67 s |
| AST AudioSet | EPYC 9V74 CPU | 32-bit | Multimodal.cpp<br>audio.cpp<br>PyTorch | **381 ms**<br>1.48 s<br>402 ms |
| AST AudioSet | EPYC 9575F CPU | 16-bit, F16 | Multimodal.cpp<br>audio.cpp<br>PyTorch | **219 ms**<br>1.42 s<br>1.42 s |
| AST AudioSet | EPYC 9575F CPU | 16-bit, BF16 | Multimodal.cpp<br>audio.cpp<br>PyTorch | **154 ms**<br>1.05 s<br>179 ms |
| WeSpeaker ResNet34-LM | EPYC 9V74 CPU | 32-bit | Multimodal.cpp<br>audio.cpp<br>ONNX Runtime<br>PyTorch | **67.3 ms**<br>838 ms<br>127 ms<br>458 ms |
| WeSpeaker ResNet34-LM | EPYC 9V74 CPU | 30 s clip, 32-bit | Multimodal.cpp<br>audio.cpp<br>ONNX Runtime<br>PyTorch | **129 ms**<br>1.57 s<br>222 ms<br>895 ms |
| WeSpeaker ResNet34-LM | EPYC 9V74 CPU | 16-bit | Multimodal.cpp<br>PyTorch | **45.6 ms**<br>495 ms |
| WeSpeaker ResNet34-LM | EPYC 9V74 CPU | 30 s clip, 16-bit | Multimodal.cpp<br>PyTorch | **79.9 ms**<br>861 ms |
| Nemotron 3 Diarization | Ryzen 9 7950X3D CPU, 8 cores | 100 s, 32-bit | Multimodal.cpp<br>audio.cpp<br>PyTorch | **675 ms**<br>2.09 s<br>702 ms |
| Nemotron 3 Diarization | Ryzen 9 7950X3D CPU, 8 cores | 100 s, low latency, 32-bit | Multimodal.cpp<br>audio.cpp<br>PyTorch | **13.9 s**<br>65.1 s<br>16.8 s |
| Nemotron 3 Diarization | Ryzen 9 7950X3D CPU, 8 cores | 100 s, 16-bit, BF16 | Multimodal.cpp<br>audio.cpp<br>PyTorch | 541 ms<br>1.54 s<br>**463 ms** |
| Nemotron 3 Diarization | Ryzen 9 7950X3D CPU, 8 cores | 100 s, low latency, 16-bit, BF16 | Multimodal.cpp<br>audio.cpp<br>PyTorch | 10.9 s<br>46.8 s<br>**10.3 s** |
| Nemotron 3 Diarization | Ryzen 9 7950X3D CPU, 8 cores | 100 s, 16-bit, F16 | Multimodal.cpp<br>audio.cpp<br>PyTorch | **719 ms**<br>2.06 s<br>3.62 s |
| Nemotron 3 Diarization | Ryzen 9 7950X3D CPU, 8 cores | 100 s, low latency, 16-bit, F16 | Multimodal.cpp<br>audio.cpp<br>PyTorch | **14.6 s**<br>63.4 s<br>75.5 s |
| Nemotron 3 Diarization | Ryzen 9 7950X3D CPU, 8 cores | 100 s, 8-bit | Multimodal.cpp<br>audio.cpp | **670 ms**<br>1.37 s |
| Nemotron 3 Diarization | Ryzen 9 7950X3D CPU, 8 cores | 100 s, low latency, 8-bit | Multimodal.cpp<br>audio.cpp | **13.4 s**<br>41.4 s |
| MiniMax-H3-Image | EPYC CPU, 64 cores | 1024x1024, 16-bit | Multimodal.cpp<br>stable-⁠diffusion.cpp<br>PyTorch | **157 s**<br>324 s<br>942 s |
| Qwen Image 2.1 | Xeon 8573C CPU, 4 cores | 256x256, 16-bit | Multimodal.cpp<br>stable-⁠diffusion.cpp<br>PyTorch | **12.3 s**<br>113 s<br>16.2 s |
| Qwen Image 2.1 | EPYC 9V45 CPU, 8 cores | 256x256, 16-bit | Multimodal.cpp<br>stable-⁠diffusion.cpp<br>PyTorch | **17.0 s**<br>41.1 s<br>17.4 s |
| FLUX.3 Klein | EPYC 9V45 CPU, 8 cores | 256x256, 16-bit | Multimodal.cpp<br>stable-⁠diffusion.cpp<br>PyTorch | **16.8 s**<br>28.4 s<br>18.2 s |
| Z-Image Turbo | EPYC 9V74 CPU, 8 cores | 256x256, 32-bit | Multimodal.cpp<br>stable-⁠diffusion.cpp<br>PyTorch | **41.7 s**<br>56.9 s<br>58.1 s |
| Z-Image Turbo | EPYC 9V74 CPU, 8 cores | 256x256, 16-bit | Multimodal.cpp<br>stable-⁠diffusion.cpp<br>PyTorch | **21.6 s**<br>38.5 s<br>24.8 s |
| Z-Image Turbo | EPYC 9V74 CPU, 8 cores | 256x256, 8-bit | Multimodal.cpp<br>stable-⁠diffusion.cpp<br>PyTorch | **23.5 s**<br>39.7 s<br>34.3 s |
| Z-Image Turbo | EPYC 9V74 CPU, 8 cores | 256x256, 4-bit | Multimodal.cpp<br>stable-⁠diffusion.cpp<br>PyTorch | **18.0 s**<br>19.4 s<br>53.1 s |
| FLUX.2 Klein | R9 7945HX CPU, 8 cores | 256x256, 16-bit | Multimodal.cpp<br>stable-⁠diffusion.cpp<br>PyTorch | 14.0 s<br>40.7 s<br>**13.2 s** |
| FLUX.2 Klein | R9 7945HX CPU, 8 cores | 256x256 editing, 16-bit | Multimodal.cpp<br>stable-⁠diffusion.cpp<br>PyTorch | 18.5 s<br>48.3 s<br>**17.3 s** |
| Qwen Image 2.1 Turbo | EPYC 9654 CPU, 16 cores | 256x256, 32-bit | Multimodal.cpp<br>stable-⁠diffusion.cpp<br>PyTorch | **22.1 s**<br>68.5 s<br>30.3 s |
| Qwen Image 2.1 Turbo | EPYC 9654 CPU, 16 cores | 256x256, 16-bit | Multimodal.cpp<br>stable-⁠diffusion.cpp<br>PyTorch | 11.3 s<br>43.6 s<br>11.3 s |
| Qwen Image 2.1 Turbo | EPYC 9654 CPU, 16 cores | 256x256, 16-bit float | Multimodal.cpp<br>stable-⁠diffusion.cpp<br>PyTorch | **21.8 s**<br>51.4 s<br>78.9 s |
| Qwen Image 2.1 Turbo | EPYC 9654 CPU, 16 cores | 256x256, 8-bit | Multimodal.cpp<br>stable-⁠diffusion.cpp<br>PyTorch | **12.5 s**<br>51.7 s<br>16.5 s |
| Qwen Image 2.1 Turbo | EPYC 9654 CPU, 16 cores | 256x256, 4-bit | Multimodal.cpp<br>stable-⁠diffusion.cpp<br>PyTorch | **10.8 s**<br>16.5 s<br>21.7 s |
| Ideogram 4.6 dev | EPYC 7742 CPU, 16 cores | 256x256, 16-bit | Multimodal.cpp<br>stable-⁠diffusion.cpp<br>PyTorch | **50.3 s**<br>130 s<br>2,574 s |
| Ideogram 4.6 dev | EPYC 7742 CPU, 16 cores | 256x256, 8-bit FP8 | Multimodal.cpp<br>stable-⁠diffusion.cpp<br>PyTorch | **110 s**<br>131 s<br>2,705 s |
| Ideogram 4.6 dev | EPYC 7742 CPU, 16 cores | 256x256, 8-bit Q8_0 | Multimodal.cpp<br>stable-⁠diffusion.cpp | **54.8 s**<br>128 s |
| Ideogram 4.6 dev | EPYC 7742 CPU, 16 cores | 256x256, 4-bit | Multimodal.cpp<br>stable-⁠diffusion.cpp | **60.0 s**<br>71.0 s |
| Ideogram 4.6 dev | GB10 Arm CPU, 20 cores | 256x256, 16-bit | Multimodal.cpp<br>stable-⁠diffusion.cpp<br>PyTorch | **34.4 s**<br>150 s<br>94.3 s |
| Ideogram 4.6 dev | GB10 Arm CPU, 20 cores | 256x256, 8-bit FP8 | Multimodal.cpp<br>stable-⁠diffusion.cpp<br>PyTorch | 155 s<br>155 s<br>**112 s** |
| Ideogram 4.6 dev | GB10 Arm CPU, 20 cores | 256x256, 8-bit Q8_0 | Multimodal.cpp<br>stable-⁠diffusion.cpp | **39.5 s**<br>110 s |
| Ideogram 4.6 dev | GB10 Arm CPU, 20 cores | 256x256, 4-bit | Multimodal.cpp<br>stable-⁠diffusion.cpp | **41.2 s**<br>105 s |
| Wan2.2 TI2V-5B | Xeon E5-2673 v3 CPU | tiny test clip, 16-bit | Multimodal.cpp<br>PyTorch | **52.2 s**<br>257 s |
| Wan2.2 TI2V-5B | Xeon E5-2673 v3 CPU | tiny test clip, repeat request, 16-bit | Multimodal.cpp<br>stable-⁠diffusion.cpp | 42.6 s<br>**25.8 s** |
| Wan2.1 T2V 1.3B | EPYC 7763 CPU | 416x240, 17 frames, 10 steps, mixed | Multimodal.cpp<br>stable-⁠diffusion.cpp | **156 s**<br>232 s |
| Wan2.1 T2V 1.3B | EPYC 7763 CPU | 416x240, 17 frames, 10 steps, 16-bit | Multimodal.cpp<br>stable-⁠diffusion.cpp<br>PyTorch | **181 s**<br>280 s<br>507 s |
| Wan2.1 T2V 1.3B | EPYC 7763 CPU | 416x240, 17 frames, 10 steps, FP16 | Multimodal.cpp<br>stable-⁠diffusion.cpp<br>PyTorch | **151 s**<br>239 s<br>451 s |
| Wan2.1 T2V 1.3B | EPYC 7763 CPU | 416x240, 17 frames, 10 steps, 32-bit | Multimodal.cpp<br>stable-⁠diffusion.cpp<br>PyTorch | 179 s<br>314 s<br>**134 s** |
| Wan2.1 T2V 1.3B | EPYC 7763 CPU | 416x240, 17 frames, 10 steps, 8-bit | Multimodal.cpp<br>stable-⁠diffusion.cpp | **168 s**<br>210 s |
| Wan2.1 T2V 1.3B | EPYC 7763 CPU | 416x240, 17 frames, 10 steps, 4-bit | Multimodal.cpp<br>stable-⁠diffusion.cpp | **138 s**<br>171 s |
| LTX-2.5 | Ryzen 9 7950X CPU, 16 cores | 768x448, 9 frames, 16-bit | Multimodal.cpp<br>stable-⁠diffusion.cpp<br>PyTorch | 238 s<br>346 s<br>**133 s** |
| LTX-2.5 | Ryzen 9 7950X CPU, 16 cores | 768x448, 9 frames, 8-bit | Multimodal.cpp<br>stable-⁠diffusion.cpp | **233 s**<br>338 s |
| LTX-2.5 distilled | Ryzen 9 9950X CPU | 768x448, 49 frames, 8-bit | Multimodal.cpp<br>stable-⁠diffusion.cpp | **290 s**<br>531 s |
