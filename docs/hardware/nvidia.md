# NVIDIA (CUDA)

## What you need

- Linux x86-64 with an NVIDIA driver compatible with CUDA 12.8. For Windows, see [Windows](windows.md).
- WSL2: use the Windows NVIDIA driver. See [CUDA on WSL2](https://docs.nvidia.com/cuda/wsl-user-guide/).
- `curl`.
- On `cudaErrorCompatNotSupportedOnDevice`, make the driver's `libcuda.so.1` take precedence over the CUDA forward compatibility library.

The Linux CUDA package:

- includes CPU support,
- gets CUDA libraries through the installer when compatible versions are missing, and
- targets these GPU architectures.

| Compute capability | Example GPUs |
|---|---|
| sm_75 | T4, RTX 20 series |
| sm_80 | A100 |
| sm_86 | RTX 30 series |
| sm_89 | RTX 40 series, L4 |
| sm_90 | H100 |
| sm_100 | B200 |
| sm_120 | RTX 50 series |

GPU support depends on the model:

| VieNeu V3 Turbo on | Compute capability |
|---|---|
| Linux | 8.0 or newer |
| Windows | 8.9 or newer |

For a single-GPU source build, see [Build from source](../build.md#cuda).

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

- Choose a GPU with `--device cuda:N`. GPU indices start at zero.
- If a model's memory estimate exceeds free GPU memory, `run` warns and continues. Try a smaller precision or `--offload 8GB`.
- All options are in the [CLI reference](../cli.md).

## Models

These models run on the GPU. The others in the catalog run on the CPU from the same download.

| Kind | Models |
|---|---|
| Speech | BreezeTTS 2, Chatterbox Turbo and its voice cloning, Drama3 Small, KittenTTS 0.8 and KittenTTS 2 Mini, Nano and Pico, KittenTTS 2 GGUF, Kokoro, Mithi V1 Flash, OmniVoice, Pokka Mini, Qwen3-TTS Base and CustomVoice, Sano, VieNeu V3 Turbo, ZONOS3-Mini |
| Transcription | Cohere Transcribe 2.0 and 2.0 Nano, IndicConformer 600M, KittenASR Tiny, Small Enhanced and Medium Enhanced, Moonshine Streaming Tiny, Small and Medium, Nemotron 3.5 ASR, Parakeet TDT 0.6B v3, Qwen3-ASR 0.6B, TinyASR, Whisper base, small, large-v3 and large-v3-turbo |
| Diarization | Nemotron 3 Diarization, pyannote Community-1 |
| Image | FLUX.2 Klein, FLUX.3 Klein, Ideogram 4.6 dev, MiniMax-H3-Image †, Qwen Image 2.1, Qwen Image 2.1 Turbo, Z-Image Turbo |
| Video | LTX-2.5, Wan2.1 T2V 1.3B, Wan2.2 TI2V-5B |
| Background removal | BiRefNet Lite |
| Upscaling | Real-ESRGAN |
| Sound classification | AST AudioSet |
| Speaker embedding | WeSpeaker ResNet34-LM |

† Requires [local model setup](../build.md#model-builds). Run `multimodal show <model>` for the precisions available on CUDA.

KittenTTS 2 GGUF defaults to the `ternary` precision on:

- Linux, from compute capability 7.5.
- Windows, on 8.9 (GeForce RTX 40). Newer GPUs default to `q8_0` there.

## Benchmarks

Time to finish one request. Peak memory, real-time users and how we measured are on the [benchmark page](../benchmarks.md).

| Model | Device | Setup | Engine | Time to finish |
|---|---|---|---|---|
| Kokoro | NVIDIA RTX 4090 | 32-bit | Multimodal.cpp<br>audio.cpp<br>PyTorch | **68.1 ms**<br>374 ms<br>121 ms |
| Chatterbox Turbo | NVIDIA RTX 4090 | 32-bit | Multimodal.cpp<br>PyTorch | **164 ms**<br>565 ms |
| Chatterbox Turbo | NVIDIA Tesla T4 | 32-bit | Multimodal.cpp<br>audio.cpp | **606 ms**<br>1.68 s |
| Qwen3-TTS Base | NVIDIA RTX 4090 | 16-bit | Multimodal.cpp<br>audio.cpp<br>PyTorch | 844 ms<br>**749 ms**<br>8.63 s |
| Qwen3-TTS CustomVoice | NVIDIA RTX 4090 | 16-bit | Multimodal.cpp<br>audio.cpp<br>PyTorch | 918 ms<br>**858 ms**<br>10.7 s |
| Qwen3-TTS 1.7B Base | NVIDIA RTX 4090 | 32-bit | Multimodal.cpp<br>audio.cpp<br>PyTorch | **1.43 s**<br>1.47 s<br>5.08 s |
| Qwen3-TTS 1.7B Base | NVIDIA RTX 4090 | 16-bit | Multimodal.cpp<br>audio.cpp<br>PyTorch | 896 ms<br>902 ms<br>6.11 s |
| Qwen3-TTS 1.7B Base | NVIDIA RTX 4090 | 8-bit | Multimodal.cpp<br>audio.cpp | 728 ms<br>**682 ms** |
| Qwen3-TTS 1.7B VoiceDesign | NVIDIA RTX 4090 | 32-bit | Multimodal.cpp<br>audio.cpp<br>PyTorch | 1.53 s<br>**1.48 s**<br>5.20 s |
| Qwen3-TTS 1.7B VoiceDesign | NVIDIA RTX 4090 | 16-bit | Multimodal.cpp<br>audio.cpp<br>PyTorch | 905 ms<br>915 ms<br>6.63 s |
| Qwen3-TTS 1.7B VoiceDesign | NVIDIA RTX 4090 | 8-bit | Multimodal.cpp<br>audio.cpp | 732 ms<br>733 ms |
| BreezeTTS 2 | NVIDIA RTX 4090 | 16-bit, F16 cache | Multimodal.cpp<br>audio.cpp | 2.82 s<br>**2.51 s** |
| BreezeTTS 2 | NVIDIA RTX 4090 | 16-bit, BF16 cache | Multimodal.cpp<br>PyTorch | 1.37 s<br>**1.20 s** |
| VieNeu V3 Turbo | NVIDIA RTX 4090 | 16-bit, BF16 | Multimodal.cpp<br>audio.cpp<br>PyTorch | **153 ms**<br>269 ms<br>486 ms |
| Drama3 Small | NVIDIA RTX 4090 | 3-bit | Multimodal.cpp<br>audio.cpp | 2.76 s<br>**2.25 s** |
| OmniVoice | NVIDIA RTX 4090 | 8-bit | Multimodal.cpp<br>audio.cpp<br>PyTorch | 304 ms<br>**260 ms**<br>272 ms |
| KittenTTS 2 | NVIDIA RTX 4090 | mixed (ternary) | Multimodal.cpp<br>PyTorch | **610 ms**<br>4.24 s |
| KittenTTS 2 | NVIDIA RTX 4090 | 8-bit | Multimodal.cpp<br>audio.cpp | 2.52 s<br>2.51 s |
| KittenTTS 2 Mini | NVIDIA RTX 4090 | 32-bit | Multimodal.cpp<br>audio.cpp<br>PyTorch | **46.7 ms**<br>230 ms<br>88.3 ms |
| KittenTTS 2 Mini | NVIDIA RTX 4090 | 8-bit | Multimodal.cpp<br>audio.cpp | **47.0 ms**<br>225 ms |
| KittenTTS 2 Nano | NVIDIA RTX 4090 | 32-bit | Multimodal.cpp<br>PyTorch | **20.7 ms**<br>63.4 ms |
| KittenTTS 2 Pico | NVIDIA RTX 4090 | 32-bit | Multimodal.cpp<br>PyTorch | **17.0 ms**<br>54.8 ms |
| KittenTTS Mini 0.8 | NVIDIA RTX 4090 | 32-bit | Multimodal.cpp<br>audio.cpp | **133 ms**<br>215 ms |
| KittenTTS Mini 0.8 | NVIDIA RTX 4090 | 8-bit | Multimodal.cpp<br>audio.cpp<br>ONNX Runtime | **192 ms**<br>220 ms<br>798 ms |
| KittenTTS Micro 0.8 | NVIDIA RTX 4090 | 32-bit | Multimodal.cpp | 131 ms |
| KittenTTS Micro 0.8 | NVIDIA RTX 4090 | 8-bit | Multimodal.cpp<br>ONNX Runtime | **165 ms**<br>429 ms |
| KittenTTS Nano 0.8 | NVIDIA RTX 4090 | 32-bit | Multimodal.cpp<br>ONNX Runtime | **135 ms**<br>218 ms |
| KittenTTS Nano 0.8 | NVIDIA RTX 4090 | 8-bit | Multimodal.cpp<br>ONNX Runtime | **164 ms**<br>412 ms |
| Mithi V1 Flash | NVIDIA RTX 4090 | 32-bit | Multimodal.cpp<br>PyTorch | **126 ms**<br>1.27 s |
| Chatterbox Turbo Clone | NVIDIA RTX 4090 | 32-bit | Multimodal.cpp<br>PyTorch | **1.11 s**<br>1.64 s |
| Whisper large-v3-turbo | NVIDIA RTX 4090 | 16-bit, greedy | Multimodal.cpp<br>audio.cpp<br>CTranslate2<br>PyTorch | 87.3 ms<br>86.4 ms<br>111 ms<br>106 ms |
| Whisper large-v3-turbo | NVIDIA RTX 4090 | 16-bit, beam 5 | Multimodal.cpp<br>CTranslate2<br>PyTorch | **109 ms**<br>117 ms<br>196 ms |
| Qwen3-ASR 0.6B | NVIDIA RTX 4090 | 16-bit | Multimodal.cpp<br>audio.cpp<br>PyTorch | **132 ms**<br>198 ms<br>197 ms |
| Parakeet TDT 0.6B v3 | NVIDIA RTX 4090 | 32-bit | Multimodal.cpp<br>audio.cpp<br>PyTorch | **46.9 ms**<br>59.3 ms<br>93.6 ms |
| Nemotron 3.5 ASR | NVIDIA RTX 4090 | 32-bit | Multimodal.cpp<br>audio.cpp<br>PyTorch | **31.1 ms**<br>55.2 ms<br>33.3 ms |
| Nemotron 3.5 ASR | NVIDIA RTX 4090 | 16-bit, F16 | Multimodal.cpp<br>audio.cpp<br>PyTorch | **40.6 ms**<br>73.4 ms<br>55.0 ms |
| Nemotron 3.5 ASR | NVIDIA RTX 4090 | 16-bit, BF16 | Multimodal.cpp<br>audio.cpp<br>PyTorch | **37.8 ms**<br>66.3 ms<br>54.4 ms |
| Nemotron 3.5 ASR | NVIDIA RTX 4090 | 8-bit | Multimodal.cpp<br>audio.cpp<br>NeMo-⁠Speech.cpp | **47.1 ms**<br>81.3 ms<br>181 ms |
| IndicConformer 600M | NVIDIA RTX 4090 | 32-bit | Multimodal.cpp<br>IndicConformer.cpp<br>PyTorch | **38.0 ms**<br>87.9 ms<br>48.4 ms |
| Cohere Transcribe 2.0 | NVIDIA RTX 4090 | 16-bit | Multimodal.cpp<br>audio.cpp<br>PyTorch | **126 ms**<br>194 ms<br>546 ms |
| Cohere Transcribe 2.0 | NVIDIA RTX 4090 | word times, 205 to 208 s recordings, 16-bit | Multimodal.cpp<br>PyTorch | **567 ms**<br>969 ms |
| Cohere Transcribe 2.0 Nano | NVIDIA RTX 4090 | 16-bit | Multimodal.cpp<br>audio.cpp<br>PyTorch | **80.5 ms**<br>113 ms<br>289 ms |
| Cohere Transcribe 2.0 Nano | NVIDIA RTX 4090 | word times, 205 to 208 s recordings, 16-bit | Multimodal.cpp<br>PyTorch | **371 ms**<br>939 ms |
| Moonshine Streaming Tiny | NVIDIA RTX 4090 | 32-bit | Multimodal.cpp<br>audio.cpp<br>PyTorch | **42.2 ms**<br>74.5 ms<br>454 ms |
| Moonshine Streaming Tiny | NVIDIA RTX 4090 | 16-bit, F16 | Multimodal.cpp<br>audio.cpp<br>PyTorch | **39.1 ms**<br>68.5 ms<br>453 ms |
| Moonshine Streaming Tiny | NVIDIA RTX 4090 | 16-bit, BF16 | Multimodal.cpp<br>PyTorch | **38.4 ms**<br>444 ms |
| Moonshine Streaming Tiny | NVIDIA RTX 4090 | 8-bit | Multimodal.cpp<br>audio.cpp | **39.2 ms**<br>64.8 ms |
| Moonshine Streaming Small | NVIDIA RTX 4090 | 32-bit | Multimodal.cpp<br>audio.cpp<br>PyTorch | **71.5 ms**<br>128 ms<br>660 ms |
| Moonshine Streaming Small | NVIDIA RTX 4090 | 16-bit, F16 | Multimodal.cpp<br>audio.cpp<br>PyTorch | **62.9 ms**<br>103 ms<br>671 ms |
| Moonshine Streaming Small | NVIDIA RTX 4090 | 16-bit, BF16 | Multimodal.cpp<br>PyTorch | **63.0 ms**<br>672 ms |
| Moonshine Streaming Small | NVIDIA RTX 4090 | 8-bit | Multimodal.cpp<br>audio.cpp | **63.1 ms**<br>115 ms |
| Moonshine Streaming Medium | NVIDIA RTX 4090 | 32-bit | Multimodal.cpp<br>audio.cpp<br>PyTorch | **105 ms**<br>163 ms<br>879 ms |
| Moonshine Streaming Medium | NVIDIA RTX 4090 | 16-bit, F16 | Multimodal.cpp<br>audio.cpp<br>PyTorch | **88.5 ms**<br>144 ms<br>921 ms |
| Moonshine Streaming Medium | NVIDIA RTX 4090 | 16-bit, BF16 | Multimodal.cpp<br>PyTorch | **89.2 ms**<br>899 ms |
| Moonshine Streaming Medium | NVIDIA RTX 4090 | 8-bit | Multimodal.cpp<br>audio.cpp | **87.1 ms**<br>143 ms |
| KittenASR Tiny | NVIDIA RTX 4090 | 16-bit | Multimodal.cpp<br>audio.cpp<br>PyTorch | **80.3 ms**<br>152 ms<br>853 ms |
| KittenASR Tiny | NVIDIA RTX 4090 | 8-bit | Multimodal.cpp<br>audio.cpp | **76.8 ms**<br>154 ms |
| KittenASR Small Enhanced | NVIDIA RTX 4090 | 16-bit | Multimodal.cpp<br>audio.cpp<br>PyTorch | **182 ms**<br>281 ms<br>1.54 s |
| KittenASR Small Enhanced | NVIDIA RTX 4090 | 8-bit | Multimodal.cpp<br>audio.cpp | **148 ms**<br>267 ms |
| KittenASR Medium Enhanced | NVIDIA RTX 4090 | 16-bit | Multimodal.cpp<br>audio.cpp<br>PyTorch | **378 ms**<br>442 ms<br>1.51 s |
| KittenASR Medium Enhanced | NVIDIA RTX 4090 | 8-bit | Multimodal.cpp<br>audio.cpp | **236 ms**<br>345 ms |
| AST AudioSet | NVIDIA RTX 4090 | 32-bit | Multimodal.cpp<br>audio.cpp<br>PyTorch | **7.6 ms**<br>12.8 ms<br>11.0 ms |
| AST AudioSet | NVIDIA RTX 4090 | 16-bit, F16 | Multimodal.cpp<br>audio.cpp<br>PyTorch | **5.8 ms**<br>12.6 ms<br>7.0 ms |
| AST AudioSet | NVIDIA RTX 4090 | 16-bit, BF16 | Multimodal.cpp<br>audio.cpp<br>PyTorch | **6.2 ms**<br>12.7 ms<br>6.9 ms |
| AST AudioSet | NVIDIA RTX 4090 | 8-bit | Multimodal.cpp<br>audio.cpp<br>PyTorch | **6.5 ms**<br>13.1 ms<br>25.5 ms |
| WeSpeaker ResNet34-LM | NVIDIA RTX 4090 | 32-bit | Multimodal.cpp<br>audio.cpp<br>ONNX Runtime<br>PyTorch | **14.8 ms**<br>62.2 ms<br>29.1 ms<br>17.6 ms |
| WeSpeaker ResNet34-LM | NVIDIA RTX 4090 | 30 s clip, 32-bit | Multimodal.cpp<br>audio.cpp<br>ONNX Runtime<br>PyTorch | **23.1 ms**<br>107 ms<br>45.4 ms<br>28.6 ms |
| WeSpeaker ResNet34-LM | NVIDIA RTX 4090 | 16-bit | Multimodal.cpp<br>PyTorch | **12.3 ms**<br>21.8 ms |
| WeSpeaker ResNet34-LM | NVIDIA RTX 4090 | 30 s clip, 16-bit | Multimodal.cpp<br>PyTorch | **22.1 ms**<br>57.9 ms |
| Nemotron 3 Diarization | NVIDIA RTX 4090 | 60 s, 32-bit | Multimodal.cpp<br>audio.cpp<br>PyTorch | **40.2 ms**<br>105 ms<br>66.9 ms |
| Nemotron 3 Diarization | NVIDIA RTX 4090 | 60 s, low latency, 32-bit | Multimodal.cpp<br>audio.cpp<br>PyTorch | **345 ms**<br>604 ms<br>635 ms |
| Nemotron 3 Diarization | NVIDIA RTX 4090 | 60 s, 16-bit, BF16 | Multimodal.cpp<br>audio.cpp<br>PyTorch | **33.2 ms**<br>105 ms<br>67.5 ms |
| Nemotron 3 Diarization | NVIDIA RTX 4090 | 60 s, low latency, 16-bit, BF16 | Multimodal.cpp<br>audio.cpp<br>PyTorch | **341 ms**<br>507 ms<br>688 ms |
| Nemotron 3 Diarization | NVIDIA RTX 4090 | 60 s, 16-bit, F16 | Multimodal.cpp<br>audio.cpp<br>PyTorch | **32.6 ms**<br>112 ms<br>69.2 ms |
| Nemotron 3 Diarization | NVIDIA RTX 4090 | 60 s, low latency, 16-bit, F16 | Multimodal.cpp<br>audio.cpp<br>PyTorch | **317 ms**<br>517 ms<br>692 ms |
| Nemotron 3 Diarization | NVIDIA RTX 4090 | 60 s, 8-bit | Multimodal.cpp<br>audio.cpp | **43.6 ms**<br>103 ms |
| Nemotron 3 Diarization | NVIDIA RTX 4090 | 60 s, low latency, 8-bit | Multimodal.cpp<br>audio.cpp | **398 ms**<br>606 ms |
| MiniMax-H3-Image | NVIDIA RTX 5090 | 512x512, 16-bit | Multimodal.cpp<br>stable-⁠diffusion.cpp | **3.59 s**<br>6.43 s |
| MiniMax-H3-Image | NVIDIA RTX 5090 | 1024x1024, 16-bit | Multimodal.cpp<br>stable-⁠diffusion.cpp<br>PyTorch | **3.78 s**<br>7.02 s<br>49.0 s |
| MiniMax-H3-Image | NVIDIA RTX 5090 | 2048x2048, 16-bit | Multimodal.cpp<br>stable-⁠diffusion.cpp<br>PyTorch | **7.87 s**<br>10.9 s<br>51.0 s |
| MiniMax-H3-Image | NVIDIA RTX 5090 | 512x512, 8-bit | Multimodal.cpp<br>stable-⁠diffusion.cpp | 2.73 s<br>**1.47 s** |
| MiniMax-H3-Image | NVIDIA RTX 5090 | 1024x1024, 8-bit | Multimodal.cpp<br>stable-⁠diffusion.cpp | 3.21 s<br>**2.23 s** |
| MiniMax-H3-Image | NVIDIA RTX 5090 | 2048x2048, 8-bit | Multimodal.cpp<br>stable-⁠diffusion.cpp | 5.89 s<br>5.84 s |
| MiniMax-H3-Image | NVIDIA RTX 4090 | 1024x1024, 16-bit | Multimodal.cpp<br>stable-⁠diffusion.cpp<br>PyTorch | **6.89 s**<br>14.1 s<br>37.0 s |
| MiniMax-H3-Image | NVIDIA RTX 4090 | 512x512, 8-bit | Multimodal.cpp<br>stable-⁠diffusion.cpp | **2.65 s**<br>3.01 s |
| MiniMax-H3-Image | NVIDIA RTX 4090 | 1024x1024, 8-bit | Multimodal.cpp<br>stable-⁠diffusion.cpp | **3.26 s**<br>4.15 s |
| MiniMax-H3-Image | NVIDIA RTX 4090 | 2048x2048, 8-bit | Multimodal.cpp<br>stable-⁠diffusion.cpp | **6.87 s**<br>9.39 s |
| Qwen Image 2.1 | NVIDIA RTX 5090 | 512x512, 16-bit | Multimodal.cpp<br>stable-⁠diffusion.cpp<br>PyTorch | 1.71 s<br>**1.49 s**<br>1.88 s |
| Qwen Image 2.1 | NVIDIA RTX 5090 | 512x512 editing, 16-bit | Multimodal.cpp<br>stable-⁠diffusion.cpp<br>PyTorch | 1.95 s<br>1.94 s<br>2.09 s |
| Qwen Image 2.1 | NVIDIA RTX 5090 | 1024x1024, 16-bit | Multimodal.cpp<br>stable-⁠diffusion.cpp<br>PyTorch | **4.00 s**<br>5.65 s<br>5.10 s |
| Qwen Image 2.1 | NVIDIA RTX 5090 | 1024x1024 editing, 16-bit | Multimodal.cpp<br>stable-⁠diffusion.cpp<br>PyTorch | **5.28 s**<br>7.49 s<br>6.42 s |
| Qwen Image 2.1 | NVIDIA RTX 4090 | 512x512, 16-bit | Multimodal.cpp<br>stable-⁠diffusion.cpp<br>PyTorch | **1.89 s**<br>2.96 s<br>2.12 s |
| Qwen Image 2.1 | NVIDIA RTX 4090 | 1024x1024, 16-bit | Multimodal.cpp<br>stable-⁠diffusion.cpp<br>PyTorch | **5.67 s**<br>8.41 s<br>6.76 s |
| FLUX.3 Klein | NVIDIA RTX 5090 | 512x512, 16-bit | Multimodal.cpp<br>stable-⁠diffusion.cpp<br>PyTorch | **937 ms**<br>1.41 s<br>1.07 s |
| FLUX.3 Klein | NVIDIA RTX 5090 | 1024x1024, 16-bit | Multimodal.cpp<br>stable-⁠diffusion.cpp<br>PyTorch | **3.29 s**<br>4.44 s<br>3.66 s |
| FLUX.3 Klein | NVIDIA RTX 4090 | 512x512, 16-bit | Multimodal.cpp<br>stable-⁠diffusion.cpp<br>PyTorch | 1.42 s<br>1.95 s<br>**1.26 s** |
| FLUX.3 Klein | NVIDIA RTX 4090 | 1024x1024, 16-bit | Multimodal.cpp<br>stable-⁠diffusion.cpp<br>PyTorch | **4.80 s**<br>6.35 s<br>4.91 s |
| Z-Image Turbo | NVIDIA RTX 4090 | 512x512, 16-bit | Multimodal.cpp<br>stable-⁠diffusion.cpp<br>PyTorch | **830 ms**<br>1.51 s<br>987 ms |
| Z-Image Turbo | NVIDIA RTX 4090 | 1024x1024, 16-bit | Multimodal.cpp<br>stable-⁠diffusion.cpp<br>PyTorch | **3.20 s**<br>4.77 s<br>3.89 s |
| Z-Image Turbo | NVIDIA RTX 4090 | 512x512, 8-bit | Multimodal.cpp<br>stable-⁠diffusion.cpp<br>PyTorch | **847 ms**<br>1.21 s<br>1.12 s |
| Z-Image Turbo | NVIDIA RTX 4090 | 1024x1024, 8-bit | Multimodal.cpp<br>stable-⁠diffusion.cpp<br>PyTorch | **3.55 s**<br>3.87 s<br>4.05 s |
| Z-Image Turbo | NVIDIA RTX 4090 | 512x512, 4-bit | Multimodal.cpp<br>stable-⁠diffusion.cpp<br>PyTorch | **883 ms**<br>1.26 s<br>1.16 s |
| Z-Image Turbo | NVIDIA RTX 4090 | 1024x1024, 4-bit | Multimodal.cpp<br>stable-⁠diffusion.cpp<br>PyTorch | **3.68 s**<br>4.05 s<br>4.06 s |
| FLUX.2 Klein | NVIDIA L4 | 512x512, 16-bit | Multimodal.cpp<br>stable-⁠diffusion.cpp<br>PyTorch | **893 ms**<br>1.58 s<br>1.00 s |
| FLUX.2 Klein | NVIDIA L4 | 1024x1024, 16-bit | Multimodal.cpp<br>stable-⁠diffusion.cpp<br>PyTorch | **3.01 s**<br>4.82 s<br>3.23 s |
| FLUX.2 Klein | NVIDIA L4 | 1024x1024 editing, 16-bit | Multimodal.cpp<br>stable-⁠diffusion.cpp<br>PyTorch | **6.25 s**<br>9.20 s<br>6.55 s |
| Qwen Image 2.1 Turbo | NVIDIA RTX 4090 | 256x256, 32-bit | Multimodal.cpp<br>stable-⁠diffusion.cpp<br>PyTorch | **7.00 s**<br>11.9 s<br>25.0 s |
| Qwen Image 2.1 Turbo | NVIDIA RTX 4090 | 512x512, 32-bit | Multimodal.cpp<br>stable-⁠diffusion.cpp<br>PyTorch | **5.50 s**<br>10.6 s<br>22.4 s |
| Qwen Image 2.1 Turbo | NVIDIA RTX 4090 | 512x512 editing, 32-bit | Multimodal.cpp<br>stable-⁠diffusion.cpp<br>PyTorch | **5.63 s**<br>10.9 s<br>20.6 s |
| Qwen Image 2.1 Turbo | NVIDIA RTX 4090 | 1024x1024, 32-bit | Multimodal.cpp<br>stable-⁠diffusion.cpp<br>PyTorch | **10.9 s**<br>17.9 s<br>39.0 s |
| Qwen Image 2.1 Turbo | NVIDIA RTX 4090 | 1024x1024 editing, 32-bit | Multimodal.cpp<br>stable-⁠diffusion.cpp<br>PyTorch | **10.0 s**<br>18.6 s<br>24.0 s |
| Qwen Image 2.1 Turbo | NVIDIA RTX 4090 | 256x256, 16-bit | Multimodal.cpp<br>stable-⁠diffusion.cpp<br>PyTorch | 1.01 s<br>1.51 s<br>995 ms |
| Qwen Image 2.1 Turbo | NVIDIA RTX 4090 | 256x256, 16-bit float | Multimodal.cpp<br>stable-⁠diffusion.cpp<br>PyTorch | 997 ms<br>1.52 s<br>1.00 s |
| Qwen Image 2.1 Turbo | NVIDIA RTX 4090 | 512x512, 16-bit | Multimodal.cpp<br>stable-⁠diffusion.cpp<br>PyTorch | **1.57 s**<br>2.43 s<br>1.67 s |
| Qwen Image 2.1 Turbo | NVIDIA RTX 4090 | 512x512, 16-bit float | Multimodal.cpp<br>stable-⁠diffusion.cpp<br>PyTorch | 1.75 s<br>2.28 s<br>1.75 s |
| Qwen Image 2.1 Turbo | NVIDIA RTX 4090 | 512x512 editing, 16-bit | Multimodal.cpp<br>stable-⁠diffusion.cpp<br>PyTorch | **1.75 s**<br>2.84 s<br>1.90 s |
| Qwen Image 2.1 Turbo | NVIDIA RTX 4090 | 512x512 editing, 16-bit float | Multimodal.cpp<br>stable-⁠diffusion.cpp<br>PyTorch | 2.22 s<br>2.81 s<br>2.18 s |
| Qwen Image 2.1 Turbo | NVIDIA RTX 4090 | 1024x1024, 16-bit | Multimodal.cpp<br>stable-⁠diffusion.cpp<br>PyTorch | **4.12 s**<br>6.55 s<br>5.04 s |
| Qwen Image 2.1 Turbo | NVIDIA RTX 4090 | 1024x1024, 16-bit float | Multimodal.cpp<br>stable-⁠diffusion.cpp<br>PyTorch | **4.51 s**<br>5.97 s<br>5.44 s |
| Qwen Image 2.1 Turbo | NVIDIA RTX 4090 | 1024x1024 editing, 16-bit | Multimodal.cpp<br>stable-⁠diffusion.cpp<br>PyTorch | **6.03 s**<br>9.03 s<br>36.9 s |
| Qwen Image 2.1 Turbo | NVIDIA RTX 4090 | 1024x1024 editing, 16-bit float | Multimodal.cpp<br>stable-⁠diffusion.cpp<br>PyTorch | **5.80 s**<br>7.94 s<br>34.2 s |
| Qwen Image 2.1 Turbo | NVIDIA RTX 4090 | 256x256, 8-bit | Multimodal.cpp<br>stable-⁠diffusion.cpp<br>PyTorch | 1.17 s<br>**590 ms**<br>1.39 s |
| Qwen Image 2.1 Turbo | NVIDIA RTX 4090 | 512x512, 8-bit | Multimodal.cpp<br>stable-⁠diffusion.cpp<br>PyTorch | 1.56 s<br>**1.33 s**<br>1.89 s |
| Qwen Image 2.1 Turbo | NVIDIA RTX 4090 | 512x512 editing, 8-bit | Multimodal.cpp<br>stable-⁠diffusion.cpp<br>PyTorch | **1.75 s**<br>1.86 s<br>2.14 s |
| Qwen Image 2.1 Turbo | NVIDIA RTX 4090 | 1024x1024, 8-bit | Multimodal.cpp<br>stable-⁠diffusion.cpp<br>PyTorch | **4.09 s**<br>4.54 s<br>4.98 s |
| Qwen Image 2.1 Turbo | NVIDIA RTX 4090 | 1024x1024 editing, 8-bit | Multimodal.cpp<br>stable-⁠diffusion.cpp<br>PyTorch | **5.51 s**<br>6.92 s<br>26.3 s |
| Qwen Image 2.1 Turbo | NVIDIA RTX 4090 | 256x256, 4-bit | Multimodal.cpp<br>stable-⁠diffusion.cpp<br>PyTorch | 786 ms<br>**610 ms**<br>1.14 s |
| Qwen Image 2.1 Turbo | NVIDIA RTX 4090 | 512x512, 4-bit | Multimodal.cpp<br>stable-⁠diffusion.cpp<br>PyTorch | 1.58 s<br>**1.21 s**<br>1.82 s |
| Qwen Image 2.1 Turbo | NVIDIA RTX 4090 | 512x512 editing, 4-bit | Multimodal.cpp<br>stable-⁠diffusion.cpp<br>PyTorch | 1.72 s<br>**1.61 s**<br>2.10 s |
| Qwen Image 2.1 Turbo | NVIDIA RTX 4090 | 1024x1024, 4-bit | Multimodal.cpp<br>stable-⁠diffusion.cpp<br>PyTorch | 4.69 s<br>**4.59 s**<br>5.44 s |
| Qwen Image 2.1 Turbo | NVIDIA RTX 4090 | 1024x1024 editing, 4-bit | Multimodal.cpp<br>stable-⁠diffusion.cpp<br>PyTorch | **5.17 s**<br>6.45 s<br>18.0 s |
| Ideogram 4.6 dev | NVIDIA RTX 3060 | 512x512, 8-bit FP8 | Multimodal.cpp<br>stable-⁠diffusion.cpp<br>PyTorch | **11.0 s**<br>12.1 s<br>24.7 s |
| Ideogram 4.6 dev | NVIDIA RTX 3060 | 1024x1024, 8-bit FP8 | Multimodal.cpp<br>stable-⁠diffusion.cpp | 43.3 s<br>**35.0 s** |
| Ideogram 4.6 dev | NVIDIA RTX 3060 | 512x512, 8-bit Q8_0 | Multimodal.cpp<br>stable-⁠diffusion.cpp | **10.1 s**<br>11.0 s |
| Ideogram 4.6 dev | NVIDIA RTX 3060 | 512x512, 4-bit | Multimodal.cpp<br>stable-⁠diffusion.cpp | 10.5 s<br>10.7 s |
| Ideogram 4.6 dev | NVIDIA RTX 3060 | 1024x1024, 4-bit | Multimodal.cpp<br>stable-⁠diffusion.cpp | 42.2 s<br>**35.8 s** |
| Ideogram 4.6 dev | NVIDIA RTX 4090 | 512x512, 16-bit | Multimodal.cpp<br>stable-⁠diffusion.cpp<br>PyTorch | **2.55 s**<br>3.95 s<br>38.2 s |
| Ideogram 4.6 dev | NVIDIA RTX 4090 | 1024x1024, 16-bit | Multimodal.cpp<br>stable-⁠diffusion.cpp<br>PyTorch | **9.49 s**<br>11.1 s<br>42.7 s |
| Ideogram 4.6 dev | NVIDIA RTX 4090 | 512x512, 8-bit FP8 | Multimodal.cpp<br>stable-⁠diffusion.cpp<br>PyTorch | 2.82 s<br>**2.21 s**<br>3.24 s |
| Ideogram 4.6 dev | NVIDIA RTX 4090 | 1024x1024, 8-bit FP8 | Multimodal.cpp<br>stable-⁠diffusion.cpp<br>PyTorch | 9.58 s<br>**8.11 s**<br>11.6 s |
| Ideogram 4.6 dev | NVIDIA RTX 4090 | 512x512, 8-bit Q8_0 | Multimodal.cpp<br>stable-⁠diffusion.cpp | 2.37 s<br>2.40 s |
| Ideogram 4.6 dev | NVIDIA RTX 4090 | 1024x1024, 8-bit Q8_0 | Multimodal.cpp<br>stable-⁠diffusion.cpp | 8.94 s<br>**7.70 s** |
| Ideogram 4.6 dev | NVIDIA RTX 4090 | 512x512, 4-bit | Multimodal.cpp<br>stable-⁠diffusion.cpp<br>PyTorch | **1.86 s**<br>2.15 s<br>2.64 s |
| Ideogram 4.6 dev | NVIDIA RTX 4090 | 1024x1024, 4-bit | Multimodal.cpp<br>stable-⁠diffusion.cpp<br>PyTorch | 8.58 s<br>**7.65 s**<br>10.9 s |
| Qwen Image Edit 2511 | NVIDIA A100 80 GB | 1024x1024 editing, 16-bit | Multimodal.cpp<br>stable-⁠diffusion.cpp<br>PyTorch | 120 s<br>139 s<br>**95.2 s** |
| Qwen Image Edit 2511 | NVIDIA A100 80 GB | 1248x832 editing of 2 pictures, 16-bit | Multimodal.cpp<br>stable-⁠diffusion.cpp<br>PyTorch | 199 s<br>221 s<br>**156 s** |
| Qwen Image Edit 2511 | NVIDIA A100 80 GB | 1024x1024 editing, 8-bit | Multimodal.cpp<br>stable-⁠diffusion.cpp | **127 s**<br>207 s |
| Qwen Image Edit 2511 | NVIDIA A100 80 GB | 1248x832 editing of 2 pictures, 8-bit | Multimodal.cpp<br>stable-⁠diffusion.cpp | **217 s**<br>329 s |
| Qwen Image Edit 2511 | NVIDIA A100 80 GB | 1024x1024 editing, 4-bit | Multimodal.cpp<br>stable-⁠diffusion.cpp | **127 s**<br>210 s |
| Qwen Image Edit 2511 | NVIDIA A100 80 GB | 1248x832 editing of 2 pictures, 4-bit | Multimodal.cpp<br>stable-⁠diffusion.cpp | **209 s**<br>333 s |
| Wan2.2 TI2V-5B | NVIDIA RTX 4090 | 768x448, 49 frames, 16-bit | Multimodal.cpp<br>stable-⁠diffusion.cpp<br>PyTorch | **18.6 s**<br>26.1 s<br>26.9 s |
| Wan2.2 TI2V-5B | NVIDIA RTX 4090 | 768x448, 49 frames, mixed | Multimodal.cpp<br>stable-⁠diffusion.cpp | **13.7 s**<br>22.9 s |
| Wan2.2 TI2V-5B | NVIDIA RTX 5090 | 768x448, 49 frames, 16-bit | Multimodal.cpp<br>stable-⁠diffusion.cpp | **14.2 s**<br>20.3 s |
| Wan2.2 TI2V-5B | NVIDIA RTX 5090 | 768x448, 49 frames, mixed | Multimodal.cpp<br>stable-⁠diffusion.cpp | **10.9 s**<br>17.8 s |
| Wan2.1 T2V 1.3B | NVIDIA RTX 4090 | 832x480, 81 frames, 50 steps, mixed | Multimodal.cpp<br>stable-⁠diffusion.cpp | **229 s**<br>254 s |
| Wan2.1 T2V 1.3B | NVIDIA RTX 4090 | 832x480, 81 frames, 50 steps, 16-bit | Multimodal.cpp<br>stable-⁠diffusion.cpp<br>PyTorch | **239 s**<br>259 s<br>261 s |
| Wan2.1 T2V 1.3B | NVIDIA RTX 4090 | 832x480, 81 frames, 50 steps, FP16 | Multimodal.cpp<br>stable-⁠diffusion.cpp<br>PyTorch | **229 s**<br>253 s<br>273 s |
| Wan2.1 T2V 1.3B | NVIDIA RTX 4090 | 832x480, 81 frames, 50 steps, 32-bit | Multimodal.cpp<br>stable-⁠diffusion.cpp<br>PyTorch | 1347 s<br>1676 s<br>**1180 s** |
| Wan2.1 T2V 1.3B | NVIDIA RTX 4090 | 832x480, 81 frames, 50 steps, 8-bit | Multimodal.cpp<br>stable-⁠diffusion.cpp | 262 s<br>**248 s** |
| Wan2.1 T2V 1.3B | NVIDIA RTX 4090 | 832x480, 81 frames, 50 steps, 4-bit | Multimodal.cpp<br>stable-⁠diffusion.cpp | 264 s<br>**247 s** |
| Wan2.1 T2V 1.3B | NVIDIA RTX 3060 12 GB | 832x480, 81 frames, 10 steps, mixed | Multimodal.cpp<br>stable-⁠diffusion.cpp | **300 s**<br>334 s |
| Wan2.1 T2V 1.3B | NVIDIA RTX 3060 12 GB | 832x480, 81 frames, 10 steps, 16-bit | Multimodal.cpp<br>stable-⁠diffusion.cpp<br>PyTorch | **302 s**<br>354 s<br>308 s |
| Wan2.1 T2V 1.3B | NVIDIA RTX 3060 12 GB | 832x480, 81 frames, 10 steps, FP16 | Multimodal.cpp<br>stable-⁠diffusion.cpp<br>PyTorch | **292 s**<br>335 s<br>402 s |
| Wan2.1 T2V 1.3B | NVIDIA RTX 3060 12 GB | 832x480, 81 frames, 10 steps, 32-bit | Multimodal.cpp<br>stable-⁠diffusion.cpp<br>PyTorch | NOT RUN<br>**410 s**<br>1497 s |
| Wan2.1 T2V 1.3B | NVIDIA RTX 3060 12 GB | 832x480, 81 frames, 10 steps, 8-bit | Multimodal.cpp<br>stable-⁠diffusion.cpp | **298 s**<br>331 s |
| Wan2.1 T2V 1.3B | NVIDIA RTX 3060 12 GB | 832x480, 81 frames, 10 steps, 4-bit | Multimodal.cpp<br>stable-⁠diffusion.cpp | **300 s**<br>332 s |
| LTX-2.5 | NVIDIA RTX 4090 | 768x448, 49 frames, 8-bit | Multimodal.cpp<br>stable-⁠diffusion.cpp | **15.3 s**<br>26.9 s |
| LTX-2.5 | NVIDIA RTX 5090 | 768x448, 49 frames, 8-bit | Multimodal.cpp<br>stable-⁠diffusion.cpp | **14.5 s**<br>22.7 s |
| LTX-2.5 | NVIDIA RTX 3060 | 768x448, 49 frames, 4-bit | Multimodal.cpp<br>stable-⁠diffusion.cpp | **87.3 s**<br>129 s |
| LTX-2.5 | NVIDIA RTX PRO 6000 | 768x448, 49 frames, 16-bit | Multimodal.cpp<br>PyTorch | **9.69 s**<br>11.4 s |
| LTX-2.5 | NVIDIA RTX PRO 6000 | 768x448, 121 frames, 16-bit | Multimodal.cpp<br>PyTorch | 25.9 s<br>26.0 s |
| LTX-2.5 | NVIDIA H100 | 768x448, 49 frames, 16-bit | Multimodal.cpp<br>PyTorch | **6.50 s**<br>7.57 s |
| LTX-2.5 | NVIDIA H100 | 768x448, 121 frames, 16-bit | Multimodal.cpp<br>PyTorch | **14.8 s**<br>15.5 s |
| LTX-2.5 | NVIDIA L40S | 768x448, 49 frames, 16-bit | Multimodal.cpp<br>stable-⁠diffusion.cpp<br>PyTorch | **19.7 s**<br>33.4 s<br>25.7 s |
| LTX-2.5 distilled | NVIDIA RTX 6000 Ada | 768x448, 49 frames, 16-bit | Multimodal.cpp<br>stable-⁠diffusion.cpp<br>PyTorch | **7.61 s**<br>11.2 s<br>13.9 s |
| LTX-2.5 distilled | NVIDIA RTX 6000 Ada | 768x448, 49 frames, 8-bit | Multimodal.cpp<br>stable-⁠diffusion.cpp | **3.35 s**<br>7.31 s |
