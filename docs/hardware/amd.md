# AMD (ROCm)

## What you need

- Linux x86-64 with a compatible AMDGPU driver. Your user must be able to access `/dev/kfd`.
- `curl`.

The ROCm download:

- is built with ROCm 7.2.4,
- includes the ROCm runtime libraries and CPU support, and
- targets these GPU architectures.

Run `rocminfo` to see your GPU's `gfx` target.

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

1. Install the compatible Windows driver and ROCDXG. See [ROCm on WSL2](https://rocm.docs.amd.com/projects/radeon-ryzen/en/latest/docs/install/installrad/wsl/howto_wsl.html).
2. Set `HSA_ENABLE_DXG_DETECTION=1` and pass `--backend rocm` to the installer.

```sh
export HSA_ENABLE_DXG_DETECTION=1
curl -fsSL https://raw.githubusercontent.com/KittenML/multimodal.cpp/main/install.sh | sh -s -- --backend rocm
```

## Run

```sh
multimodal run kokoro "Hello" -o hello.wav
```

- Choose a GPU with `--device rocm:N`. GPU indices start at zero.
- If a model's memory estimate exceeds free GPU memory, `run` warns and continues. Try a smaller precision or `--offload 8GB`.
- All options are in the [CLI reference](../cli.md).

## Models

These models run on the GPU. The others in the catalog run on the CPU from the same download.

| Kind | Models |
|---|---|
| Speech | BreezeTTS 2, Chatterbox Turbo, Drama3 Small, KittenTTS 2 GGUF, Kokoro, Mithi V1 Flash, OmniVoice, Qwen3-TTS Base and CustomVoice, Sano, VieNeu V3 Turbo |
| Transcription | Cohere Transcribe 2.0 and 2.0 Nano, IndicConformer 600M, KittenASR Tiny, Small Enhanced and Medium Enhanced, Moonshine Streaming Tiny, Small and Medium, Nemotron 3.5 ASR streaming, Parakeet TDT 0.6B v3, Qwen3-ASR 0.6B, Whisper large-v3-turbo |
| Sound classification | AST AudioSet |
| Image | FLUX.2 Klein, FLUX.3 Klein, Ideogram 4.6 dev, MiniMax-H3-Image †, Qwen Image 2.1 and 2.1 Turbo, Z-Image Turbo |
| Video | LTX-2.5, Wan2.1 T2V 1.3B, Wan2.2 TI2V-5B |
| Diarization | Nemotron 3 Diarization |
| Speaker embedding | WeSpeaker ResNet34-LM |

† Requires [local model setup](../build.md#model-builds). Run `multimodal show <model>` for the precisions available on ROCm.

| Model | Condition | GPU targets |
|---|---|---|
| VieNeu V3 Turbo | Needed to run on the GPU | gfx1100, gfx1101, gfx1102, gfx1150, gfx1151, gfx1200, gfx1201 |
| KittenTTS 2 GGUF | Defaults to the `ternary` precision | gfx1100, gfx1101, gfx1102, gfx1200, gfx1201 |

## Benchmarks

Time to finish one request. Peak memory, real-time users and how we measured are on the [benchmark page](../benchmarks.md).

| Model | Device | Setup | Engine | Time to finish |
|---|---|---|---|---|
| Kokoro | AMD Radeon RX 7900 XTX | 32-bit | Multimodal.cpp<br>audio.cpp<br>PyTorch | **113 ms**<br>631 ms<br>367 ms |
| Chatterbox Turbo | AMD Radeon RX 7900 XTX | 32-bit | Multimodal.cpp<br>audio.cpp<br>PyTorch | **344 ms**<br>1.56 s<br>1.36 s |
| Qwen3-TTS Base | AMD Radeon RX 7900 XTX | 32-bit | Multimodal.cpp<br>audio.cpp<br>PyTorch | **744 ms**<br>981 ms<br>2.90 s |
| Qwen3-TTS CustomVoice | AMD Radeon RX 7900 XTX | 32-bit | Multimodal.cpp<br>audio.cpp<br>PyTorch | **1.05 s**<br>1.43 s<br>4.89 s |
| Qwen3-TTS 1.7B Base | AMD Radeon RX 7900 XTX | 32-bit | Multimodal.cpp<br>audio.cpp<br>PyTorch | **1.97 s**<br>2.72 s<br>8.52 s |
| Qwen3-TTS 1.7B Base | AMD Radeon RX 7900 XTX | 16-bit | Multimodal.cpp<br>audio.cpp<br>PyTorch | **1.54 s**<br>2.22 s<br>7.06 s |
| Qwen3-TTS 1.7B Base | AMD Radeon RX 7900 XTX | 8-bit | Multimodal.cpp<br>audio.cpp | **1.09 s**<br>1.96 s |
| Qwen3-TTS 1.7B VoiceDesign | AMD Radeon RX 7900 XTX | 32-bit | Multimodal.cpp<br>audio.cpp<br>PyTorch | **1.90 s**<br>2.51 s<br>8.77 s |
| Qwen3-TTS 1.7B VoiceDesign | AMD Radeon RX 7900 XTX | 16-bit | Multimodal.cpp<br>audio.cpp<br>PyTorch | **1.46 s**<br>2.07 s<br>6.73 s |
| Qwen3-TTS 1.7B VoiceDesign | AMD Radeon RX 7900 XTX | 8-bit | Multimodal.cpp<br>audio.cpp | **1.11 s**<br>1.91 s |
| BreezeTTS 2 | AMD Radeon RX 7900 XTX | 32-bit | Multimodal.cpp<br>PyTorch | **5.33 s**<br>26.0 s |
| BreezeTTS 2 | AMD Radeon RX 7900 XTX | 16-bit | Multimodal.cpp<br>audio.cpp | 5.70 s<br>5.79 s |
| Sano | AMD Radeon RX 7900 XTX | 32-bit | Multimodal.cpp<br>audio.cpp | **12.0 ms**<br>31.2 ms |
| VieNeu V3 Turbo | AMD Radeon RX 7900 XTX | 16-bit, BF16 | Multimodal.cpp<br>audio.cpp<br>PyTorch | **278 ms**<br>1.02 s<br>933 ms |
| Drama3 Small | AMD Radeon RX 7900 XTX | 3-bit | Multimodal.cpp<br>audio.cpp | 7.27 s<br>**5.75 s** |
| OmniVoice | AMD Radeon RX 7900 XTX | 8-bit | Multimodal.cpp<br>audio.cpp<br>PyTorch | 741 ms<br>**662 ms**<br>2.82 s |
| KittenTTS 2 | AMD Radeon RX 7900 XTX | mixed (ternary) | Multimodal.cpp<br>PyTorch | **1.91 s**<br>12.3 s |
| KittenTTS 2 | AMD Radeon RX 7900 XTX | 8-bit | Multimodal.cpp<br>audio.cpp | 6.32 s<br>**6.01 s** |
| Mithi V1 Flash | AMD Radeon RX 7900 XTX | 32-bit | Multimodal.cpp<br>PyTorch | **387 ms**<br>5.89 s |
| Whisper large-v3-turbo | AMD Radeon RX 7900 XTX | 32-bit | Multimodal.cpp<br>audio.cpp<br>CTranslate2<br>PyTorch | **299 ms**<br>912 ms<br>618 ms<br>535 ms |
| Qwen3-ASR 0.6B | AMD Radeon RX 7900 XTX | 16-bit | Multimodal.cpp<br>audio.cpp<br>PyTorch | **212 ms**<br>392 ms<br>344 ms |
| Parakeet TDT 0.6B v3 | AMD Radeon RX 7900 XTX | 32-bit | Multimodal.cpp<br>audio.cpp<br>PyTorch | 258 ms<br>361 ms<br>**250 ms** |
| Nemotron 3.5 ASR | AMD Radeon RX 7900 XTX | 32-bit | Multimodal.cpp<br>audio.cpp<br>PyTorch | **277 ms**<br>501 ms<br>591 ms |
| Nemotron 3.5 ASR | AMD Radeon RX 7900 XTX | 16-bit, F16 | Multimodal.cpp<br>audio.cpp<br>PyTorch | 181 ms<br>362 ms<br>178 ms |
| Nemotron 3.5 ASR | AMD Radeon RX 7900 XTX | 16-bit, BF16 | Multimodal.cpp<br>audio.cpp<br>PyTorch | 211 ms<br>411 ms<br>**191 ms** |
| Nemotron 3.5 ASR | AMD Radeon RX 7900 XTX | 8-bit | Multimodal.cpp<br>audio.cpp | **211 ms**<br>413 ms |
| IndicConformer 600M | AMD Radeon RX 7900 XTX | 32-bit | Multimodal.cpp<br>IndicConformer.cpp<br>PyTorch | **57.7 ms**<br>125 ms<br>443 ms |
| Cohere Transcribe 2.0 | AMD Radeon RX 7900 XTX | 16-bit | Multimodal.cpp<br>audio.cpp<br>PyTorch | **216 ms**<br>355 ms<br>669 ms |
| Cohere Transcribe 2.0 Nano | AMD Radeon RX 7900 XTX | 16-bit | Multimodal.cpp<br>audio.cpp<br>PyTorch | **125 ms**<br>213 ms<br>413 ms |
| Moonshine Streaming Tiny | AMD Radeon RX 7900 XTX | 32-bit | Multimodal.cpp<br>audio.cpp<br>PyTorch | **84.4 ms**<br>107 ms<br>244 ms |
| Moonshine Streaming Tiny | AMD Radeon RX 7900 XTX | 16-bit, F16 | Multimodal.cpp<br>audio.cpp<br>PyTorch | **73.6 ms**<br>103 ms<br>230 ms |
| Moonshine Streaming Tiny | AMD Radeon RX 7900 XTX | 16-bit, BF16 | Multimodal.cpp<br>PyTorch | **75.9 ms**<br>231 ms |
| Moonshine Streaming Tiny | AMD Radeon RX 7900 XTX | 8-bit | Multimodal.cpp<br>audio.cpp | **90.5 ms**<br>113 ms |
| Moonshine Streaming Small | AMD Radeon RX 7900 XTX | 32-bit | Multimodal.cpp<br>audio.cpp<br>PyTorch | **125 ms**<br>169 ms<br>476 ms |
| Moonshine Streaming Small | AMD Radeon RX 7900 XTX | 16-bit, F16 | Multimodal.cpp<br>audio.cpp<br>PyTorch | **117 ms**<br>161 ms<br>341 ms |
| Moonshine Streaming Small | AMD Radeon RX 7900 XTX | 16-bit, BF16 | Multimodal.cpp<br>PyTorch | **119 ms**<br>361 ms |
| Moonshine Streaming Small | AMD Radeon RX 7900 XTX | 8-bit | Multimodal.cpp<br>audio.cpp | **133 ms**<br>186 ms |
| Moonshine Streaming Medium | AMD Radeon RX 7900 XTX | 32-bit | Multimodal.cpp<br>audio.cpp<br>PyTorch | **180 ms**<br>237 ms<br>545 ms |
| Moonshine Streaming Medium | AMD Radeon RX 7900 XTX | 16-bit, F16 | Multimodal.cpp<br>audio.cpp<br>PyTorch | **162 ms**<br>215 ms<br>460 ms |
| Moonshine Streaming Medium | AMD Radeon RX 7900 XTX | 16-bit, BF16 | Multimodal.cpp<br>PyTorch | **160 ms**<br>454 ms |
| Moonshine Streaming Medium | AMD Radeon RX 7900 XTX | 8-bit | Multimodal.cpp<br>audio.cpp | **175 ms**<br>250 ms |
| KittenASR Tiny | AMD Radeon RX 7900 XTX | 16-bit | Multimodal.cpp<br>audio.cpp<br>PyTorch | **182 ms**<br>350 ms<br>727 ms |
| KittenASR Tiny | AMD Radeon RX 7900 XTX | 8-bit | Multimodal.cpp<br>audio.cpp | **189 ms**<br>396 ms |
| KittenASR Small Enhanced | AMD Radeon RX 7900 XTX | 16-bit | Multimodal.cpp<br>audio.cpp<br>PyTorch | **361 ms**<br>542 ms<br>1.00 s |
| KittenASR Small Enhanced | AMD Radeon RX 7900 XTX | 8-bit | Multimodal.cpp<br>audio.cpp | **339 ms**<br>607 ms |
| KittenASR Medium Enhanced | AMD Radeon RX 7900 XTX | 16-bit | Multimodal.cpp<br>audio.cpp<br>PyTorch | **602 ms**<br>737 ms<br>1.43 s |
| KittenASR Medium Enhanced | AMD Radeon RX 7900 XTX | 8-bit | Multimodal.cpp<br>audio.cpp | **438 ms**<br>663 ms |
| AST AudioSet | AMD Radeon RX 7900 XTX | 32-bit | Multimodal.cpp<br>audio.cpp<br>PyTorch | **24.7 ms**<br>37.7 ms<br>43.6 ms |
| WeSpeaker ResNet34-LM | AMD Radeon RX 7900 XTX | 32-bit | Multimodal.cpp<br>audio.cpp<br>PyTorch | 9.7 ms<br>63.7 ms<br>**9.0 ms** |
| WeSpeaker ResNet34-LM | AMD Radeon RX 7900 XTX | 16-bit | Multimodal.cpp<br>PyTorch | **10.1 ms**<br>10.8 ms |
| WeSpeaker ResNet34-LM | AMD Radeon RX 7900 XTX | 30 s clip, 32-bit | Multimodal.cpp<br>audio.cpp<br>PyTorch | 19.2 ms<br>105 ms<br>**14.4 ms** |
| WeSpeaker ResNet34-LM | AMD Radeon RX 7900 XTX | 30 s clip, 16-bit | Multimodal.cpp<br>PyTorch | **18.9 ms**<br>20.5 ms |
| Nemotron 3 Diarization | AMD Radeon RX 7900 XT | 60 s, 32-bit | Multimodal.cpp<br>audio.cpp<br>PyTorch | **89.5 ms**<br>231 ms<br>173 ms |
| Nemotron 3 Diarization | AMD Radeon RX 7900 XT | 60 s, low latency, 32-bit | Multimodal.cpp<br>audio.cpp<br>PyTorch | **1.31 s**<br>3.82 s<br>2.42 s |
| Nemotron 3 Diarization | AMD Radeon RX 7900 XT | 60 s, 16-bit, BF16 | Multimodal.cpp<br>audio.cpp<br>PyTorch | **65.8 ms**<br>133 ms<br>83.1 ms |
| Nemotron 3 Diarization | AMD Radeon RX 7900 XT | 60 s, low latency, 16-bit, BF16 | Multimodal.cpp<br>audio.cpp<br>PyTorch | **747 ms**<br>1.57 s<br>1.07 s |
| Nemotron 3 Diarization | AMD Radeon RX 7900 XT | 60 s, 16-bit, F16 | Multimodal.cpp<br>audio.cpp<br>PyTorch | **64.8 ms**<br>127 ms<br>81.7 ms |
| Nemotron 3 Diarization | AMD Radeon RX 7900 XT | 60 s, low latency, 16-bit, F16 | Multimodal.cpp<br>audio.cpp<br>PyTorch | **740 ms**<br>1.55 s<br>1.05 s |
| Nemotron 3 Diarization | AMD Radeon RX 7900 XT | 60 s, 8-bit | Multimodal.cpp<br>audio.cpp | **66.0 ms**<br>129 ms |
| Nemotron 3 Diarization | AMD Radeon RX 7900 XT | 60 s, low latency, 8-bit | Multimodal.cpp<br>audio.cpp | **743 ms**<br>1.40 s |
| MiniMax-H3-Image | AMD Radeon RX 7900 XTX | 1024x1024, 16-bit | Multimodal.cpp<br>stable-⁠diffusion.cpp<br>PyTorch | **38.7 s**<br>47.9 s<br>275 s |
| Qwen Image 2.1 | AMD Radeon RX 7900 XTX | 512x512, 16-bit | Multimodal.cpp<br>stable-⁠diffusion.cpp<br>PyTorch | **4.23 s**<br>9.29 s<br>5.44 s |
| Qwen Image 2.1 | AMD Radeon RX 7900 XTX | 1024x1024, 16-bit | Multimodal.cpp<br>stable-⁠diffusion.cpp<br>PyTorch | **13.2 s**<br>33.3 s<br>17.5 s |
| Qwen Image 2.1 | AMD Radeon RX 9070 XT | 512x512, 16-bit | Multimodal.cpp<br>stable-⁠diffusion.cpp | **3.21 s**<br>9.22 s |
| Qwen Image 2.1 | AMD Radeon RX 9070 XT | 1024x1024, 16-bit | Multimodal.cpp<br>stable-⁠diffusion.cpp | **10.5 s**<br>19.8 s |
| FLUX.3 Klein | AMD Radeon RX 7900 XTX | 512x512, 16-bit | Multimodal.cpp<br>stable-⁠diffusion.cpp | **2.84 s**<br>3.41 s |
| FLUX.3 Klein | AMD Radeon RX 7900 XTX | 1024x1024, 16-bit | Multimodal.cpp<br>stable-⁠diffusion.cpp | **10.3 s**<br>14.4 s |
| FLUX.3 Klein | AMD Radeon RX 9070 XT | 512x512, 16-bit | Multimodal.cpp<br>stable-⁠diffusion.cpp<br>PyTorch | 2.15 s<br>3.62 s<br>2.13 s |
| FLUX.3 Klein | AMD Radeon RX 9070 XT | 1024x1024, 16-bit | Multimodal.cpp<br>stable-⁠diffusion.cpp<br>PyTorch | **7.65 s**<br>10.9 s<br>8.91 s |
| Z-Image Turbo | AMD Radeon RX 7900 XTX | 512x512, 16-bit | Multimodal.cpp<br>stable-⁠diffusion.cpp<br>PyTorch | 1.99 s<br>4.28 s<br>2.02 s |
| Z-Image Turbo | AMD Radeon RX 7900 XTX | 1024x1024, 16-bit | Multimodal.cpp<br>stable-⁠diffusion.cpp<br>PyTorch | **7.79 s**<br>14.5 s<br>26.8 s |
| Z-Image Turbo | AMD Radeon RX 7900 XTX | 512x512, 8-bit | Multimodal.cpp<br>stable-⁠diffusion.cpp<br>PyTorch | **2.11 s**<br>2.40 s<br>2.19 s |
| Z-Image Turbo | AMD Radeon RX 7900 XTX | 1024x1024, 8-bit | Multimodal.cpp<br>stable-⁠diffusion.cpp<br>PyTorch | **8.34 s**<br>10.3 s<br>8.69 s |
| Z-Image Turbo | AMD Radeon RX 7900 XTX | 512x512, 4-bit | Multimodal.cpp<br>stable-⁠diffusion.cpp<br>PyTorch | **2.14 s**<br>2.48 s<br>2.30 s |
| Z-Image Turbo | AMD Radeon RX 7900 XTX | 1024x1024, 4-bit | Multimodal.cpp<br>stable-⁠diffusion.cpp<br>PyTorch | **7.96 s**<br>10.1 s<br>8.21 s |
| FLUX.2 Klein | AMD Radeon RX 7900 XTX | 512x512, 16-bit | Multimodal.cpp<br>stable-⁠diffusion.cpp<br>PyTorch | **849 ms**<br>1.18 s<br>900 ms |
| FLUX.2 Klein | AMD Radeon RX 7900 XTX | 1024x1024, 16-bit | Multimodal.cpp<br>stable-⁠diffusion.cpp<br>PyTorch | **2.68 s**<br>3.74 s<br>3.37 s |
| FLUX.2 Klein | AMD Radeon RX 7900 XTX | 1024x1024 editing, 16-bit | Multimodal.cpp<br>stable-⁠diffusion.cpp | **5.26 s**<br>7.18 s |
| Qwen Image 2.1 Turbo | AMD Radeon RX 7900 XTX | 512x512, 16-bit | Multimodal.cpp<br>stable-⁠diffusion.cpp<br>PyTorch | **2.97 s**<br>6.05 s<br>3.59 s |
| Qwen Image 2.1 Turbo | AMD Radeon RX 7900 XTX | 1024x1024, 16-bit | Multimodal.cpp<br>stable-⁠diffusion.cpp<br>PyTorch | **9.63 s**<br>21.7 s<br>13.0 s |
| Ideogram 4.6 dev | AMD Radeon RX 7900 XTX | 512x512, 16-bit | Multimodal.cpp<br>stable-⁠diffusion.cpp | **4.66 s**<br>10.1 s |
| Ideogram 4.6 dev | AMD Radeon RX 7900 XTX | 1024x1024, 16-bit | Multimodal.cpp<br>stable-⁠diffusion.cpp | **19.1 s**<br>36.0 s |
| Ideogram 4.6 dev | AMD Radeon RX 7900 XTX | 512x512, 8-bit FP8 | Multimodal.cpp<br>stable-⁠diffusion.cpp<br>PyTorch | 7.02 s<br>**5.85 s**<br>7.23 s |
| Ideogram 4.6 dev | AMD Radeon RX 7900 XTX | 1024x1024, 8-bit FP8 | Multimodal.cpp<br>stable-⁠diffusion.cpp | 21.4 s<br>21.8 s |
| Ideogram 4.6 dev | AMD Radeon RX 7900 XTX | 512x512, 8-bit Q8_0 | Multimodal.cpp<br>stable-⁠diffusion.cpp | **4.97 s**<br>5.13 s |
| Ideogram 4.6 dev | AMD Radeon RX 7900 XTX | 1024x1024, 8-bit Q8_0 | Multimodal.cpp<br>stable-⁠diffusion.cpp | 20.1 s<br>20.4 s |
| Ideogram 4.6 dev | AMD Radeon RX 7900 XTX | 512x512, 4-bit | Multimodal.cpp<br>stable-⁠diffusion.cpp<br>PyTorch | **4.62 s**<br>4.89 s<br>7.27 s |
| Ideogram 4.6 dev | AMD Radeon RX 7900 XTX | 1024x1024, 4-bit | Multimodal.cpp<br>stable-⁠diffusion.cpp<br>PyTorch | **19.1 s**<br>20.8 s<br>27.6 s |
| Wan2.2 TI2V-5B | AMD Radeon RX 7900 XTX | 768x448, 49 frames, 16-bit | Multimodal.cpp<br>PyTorch | **41.9 s**<br>57.6 s |
| Wan2.2 TI2V-5B | AMD Radeon RX 7900 XTX | 768x448, 49 frames, mixed | Multimodal.cpp<br>stable-⁠diffusion.cpp | **29.1 s**<br>69.2 s |
| Wan2.2 TI2V-5B | AMD Instinct MI350X | 512x320, 9 frames, 16-bit | Multimodal.cpp<br>PyTorch | 1.62 s<br>**1.48 s** |
| Wan2.1 T2V 1.3B | AMD Radeon RX 9070 XT | 832x480, 81 frames, 10 steps, mixed, peer VAE tiling | Multimodal.cpp<br>stable-⁠diffusion.cpp | NOT RUN<br>217 s |
| Wan2.1 T2V 1.3B | AMD Radeon RX 7900 XTX | 832x480, 81 frames, 10 steps, mixed, peer CPU offload | Multimodal.cpp<br>stable-⁠diffusion.cpp | **112 s**<br>337 s |
| Wan2.1 T2V 1.3B | AMD Radeon RX 7900 XTX | 832x480, 81 frames, 10 steps, mixed, resident weights | Multimodal.cpp<br>stable-⁠diffusion.cpp | 109 s<br>331 s |
| Wan2.1 T2V 1.3B | AMD Radeon RX 7900 XTX | 832x480, 81 frames, 10 steps, 16-bit | Multimodal.cpp<br>stable-⁠diffusion.cpp<br>PyTorch | **112 s**<br>339 s<br>991 s |
| Wan2.1 T2V 1.3B | AMD Radeon RX 7900 XTX | 832x480, 81 frames, 10 steps, FP16 | Multimodal.cpp<br>stable-⁠diffusion.cpp<br>PyTorch | **115 s**<br>338 s<br>1003 s |
| Wan2.1 T2V 1.3B | AMD Radeon RX 7900 XTX | 832x480, 81 frames, 10 steps, 32-bit | Multimodal.cpp<br>stable-⁠diffusion.cpp<br>PyTorch | **427 s**<br>489 s<br>2154 s |
| Wan2.1 T2V 1.3B | AMD Radeon RX 7900 XTX | 832x480, 81 frames, 10 steps, 8-bit | Multimodal.cpp<br>stable-⁠diffusion.cpp | **117 s**<br>340 s |
| Wan2.1 T2V 1.3B | AMD Radeon RX 7900 XTX | 832x480, 81 frames, 10 steps, 4-bit | Multimodal.cpp<br>stable-⁠diffusion.cpp | **118 s**<br>346 s |
| LTX-2.5 | AMD Instinct MI350X | 768x448, 49 frames, 16-bit | Multimodal.cpp<br>PyTorch | 16.0 s<br>**11.4 s** |
| LTX-2.5 | AMD Radeon RX 9070 XT | 768x448, 49 frames, 4-bit | Multimodal.cpp<br>stable-⁠diffusion.cpp | **43.9 s**<br>60.9 s |
| LTX-2.5 distilled | AMD Radeon RX 7900 XTX | 768x448, 49 frames, 16-bit | Multimodal.cpp<br>stable-⁠diffusion.cpp | **156 s**<br>252 s |
| LTX-2.5 distilled | AMD Radeon RX 7900 XTX | 768x448, 49 frames, 8-bit | Multimodal.cpp<br>stable-⁠diffusion.cpp | **38.8 s**<br>76.1 s |
