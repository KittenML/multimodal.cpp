<p align="center">
  <img src="docs/multimodal-banner.png" alt="KittenML Multimodal.cpp" width="800">
</p>

<h1 align="center">Multimodal.cpp by KittenML</h1>

<p align="center">
  <a href="https://huggingface.co/KittenML/multimodal.cpp-ggufs"><img src="https://img.shields.io/badge/Hugging%20Face-GGUF%20models-orange" alt="Hugging Face GGUF models"></a>
  <a href="https://discord.com/invite/VJ86W4SURW"><img src="https://img.shields.io/badge/Discord-Join%20Community-5865F2?logo=discord&amp;logoColor=white" alt="Discord"></a>
  <a href="https://kittenml.com"><img src="https://img.shields.io/badge/Website-kittenml.com-blue" alt="Website"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-Apache_2.0-green.svg" alt="Apache 2.0 license"></a>
  <a href="https://github.com/KittenML/inferencekit"><img src="https://img.shields.io/badge/InferenceKit-635BFF" alt="InferenceKit"></a>
</p>

<h3 align="center">The fastest engine for local speech, transcription, image and video models, with the least memory.</h3>

<p align="center">One CLI. One production-ready server for many users at once.</p>

<p align="center">
  <a href="#quickstart"><strong>Quickstart</strong></a> ·
  <a href="#models">Supported Models</a> ·
  <a href="#run-on-your-hardware">Hardware</a> ·
  <a href="#benchmarks">Benchmarks</a> ·
  <a href="docs/server.md">API Reference</a> ·
  <a href="#documentation">Documentation</a>
</p>

<p align="center">
  <sub>Built and benchmarked with <a href="https://github.com/KittenML/inferencekit">InferenceKit</a>.</sub>
</p>

---

Multimodal.cpp is an open-source C++ engine by KittenML that runs text-to-speech, speech-to-text, image generation and video generation models locally. Use it from the command line or as an OpenAI-compatible API server, on CPUs, NVIDIA and AMD GPUs, Apple silicon, Android and iPhone. No Python.

## Features

### Text-to-speech

- **Voice cloning** from a short clip (Qwen3-TTS Base, OmniVoice, BreezeTTS 2, Chatterbox, Chatterbox Turbo, VoxCPM2). Save a voice and use it by name.
- **Preset voices and speed control.** Several voices in one text with `[voice:NAME]`, pauses with `[pause:1s]`.
- **Streaming** as PCM, server-sent events or WebSocket.
- **WAV, MP3, Opus, AAC, FLAC or PCM** output.
- **Pipe text in** from your favourite LLM engine, or any program, to turn its answer into speech: `ollama run llama3.2 "Tell me a joke" | multimodal run kokoro -o joke.wav`. Use [`--play`](docs/cli.md) instead of `-o joke.wav` to hear it while it is still being written.

### Speech-to-text

- **Live**, from your microphone (`multimodal listen`, Linux, macOS and Windows), over WebSocket or as an [OpenAI Realtime session](docs/server.md#openai-realtime-transcription).
- **Audio and video files**, several at once, with SRT or WebVTT subtitles from models that give times.
- **[Speaker diarization](docs/cli.md#who-said-what)** adds speaker labels when transcribing a recording with a model that provides word timestamps.
- **Skip silence and noise** with `--set vad=true`.
- **Word alignment** for a known transcript with [Qwen3-ForcedAligner](docs/models/qwen3-forced-aligner.md).

### Image and video generation

- **Make and edit pictures**, up to 10 per request, from text or your own images.
- **Video** from text or a first frame.

### Server and apps

- **OpenAI-compatible API** for speech, transcription, images and video.
- **Works with [Open WebUI, SillyTavern, n8n and other apps](docs/apps.md)**, and with [Claude Code, Codex and other agents](docs/agents.md) through `multimodal mcp`.
- **Voice for [Home Assistant](docs/home-assistant.md)**, through the Wyoming protocol proxy wyoming_openai.
- **[Built-in web page](docs/ui.md)**, opened by `multimodal run`.
- **Models load on demand** and unload when idle.

### Install and hardware

- **CPU, NVIDIA, AMD and Apple GPUs**, on Linux, macOS, Windows, Android and iPhone.
- **Several precisions**, from `f32` to `q4_k`: pick one with `model:precision`.
- **No Python**.
- **Works offline** once a model is downloaded; downloads resume and are checked.
- **[Smaller builds](docs/build.md#smaller-builds)** with only the models you need.

## Quickstart

On Linux or macOS, install and generate `hello.wav`. For Windows, see the [Windows guide](docs/hardware/windows.md).

The installer needs `curl`. The Linux CPU downloads need glibc 2.36 or newer, for example Debian 12, Raspberry Pi OS 12 or Ubuntu 24.04; the CUDA and ROCm downloads need 2.38. On older systems, [build from source](docs/build.md).

```sh
curl -fsSL https://raw.githubusercontent.com/KittenML/multimodal.cpp/main/install.sh | sh
export PATH="${MULTIMODAL_PREFIX:-$HOME/.local}/bin:$PATH"
multimodal run kokoro "Hello" -o hello.wav
multimodal run whisper-turbo hello.wav
```

The last command writes the speech back as text. Each model is downloaded on its first run. To use them in your browser, open the page:

```sh
multimodal run
```

It opens a page, normally at http://127.0.0.1:8000, where you can download models, make speech, pictures and videos, and transcribe recordings. See [Local page](docs/ui.md). For apps and API clients, start the server with [`multimodal serve`](docs/server.md).

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/local-page-dark.png">
    <img src="docs/local-page-light.png" alt="The local page with a text for three voices and three finished recordings" width="800">
  </picture>
</p>

You can also request a WAV file from another terminal.

```sh
curl -fsS http://127.0.0.1:8000/v1/audio/speech \
  -H 'Content-Type: application/json' \
  -d '{"model":"kokoro","input":"Hello","response_format":"wav"}' \
  -o hello.wav
```

The downloads include engines for many models. To build and install only what you need, end the install line with `sh -s -- --only kokoro` (Windows: set `$env:MULTIMODAL_ONLY='kokoro'` first); see [Smaller builds](docs/build.md#smaller-builds).

## Run on your hardware

Each guide lists what you need, the install command, an example run, the models that run there and benchmark results.

| Hardware | Guide | What you need |
|---|---|---|
| Linux CPU | [Linux CPU](docs/hardware/linux-cpu.md) | x86-64 with AVX2, or ARM64 |
| NVIDIA (CUDA) | [NVIDIA](docs/hardware/nvidia.md) | Driver for CUDA 12.8 on Linux. Turing (sm_75) to Blackwell (sm_120) |
| AMD (ROCm) | [AMD](docs/hardware/amd.md) | AMDGPU driver and `/dev/kfd` access. RDNA2 to RDNA4, Instinct MI300 and MI350 |
| Apple Silicon (Mac) | [Mac](docs/hardware/mac.md) | macOS 15 or later |
| Windows | [Windows](docs/hardware/windows.md) | x64 Windows and PowerShell. For NVIDIA, a driver for CUDA 13.0. The GPU download is built for RTX 40 series and L4 |
| Android | [Android](docs/hardware/android.md) | arm64 phone with Android 10 or later and an ARMv8.2-A CPU. Termux, or adb on a computer |
| iPhone | [iPhone](docs/hardware/iphone.md) | iPhone with iOS 17.4 or later, a USB cable, an Apple ID, and a Linux, Windows or Apple silicon Mac computer |

## Benchmarks

![How many times faster Multimodal.cpp finishes one request than other engines and each model's original code, for each model and device](docs/benchmark-latency.png)

[All benchmark results](docs/benchmarks.md)

## Models

The table lists model backends. Prebuilt coverage varies by OS; each [hardware guide](#run-on-your-hardware) lists the models in its download. Run `multimodal show kokoro` for Kokoro's precision and device combinations.

| Kind | Model | Precisions | Platforms |
|---|---|---|---|
| Speech | [`breeze`](docs/models/breeze.md) | f32, bf16, f16, q8_0, q4_k | CPU, CUDA, ROCm, Metal |
| Speech | [`chatterbox`](docs/models/chatterbox.md) | f32, bf16, f16, q8_0 | CPU, CUDA, ROCm, Metal (macOS) |
| Speech | [`chatterbox-multilingual`](docs/models/chatterbox.md) | f32, bf16, f16, q8_0 | CPU, CUDA, ROCm, Metal (macOS) |
| Speech | [`chatterbox-turbo`](docs/models/chatterbox-turbo.md) | f32, bf16, f16, q8_0, q4_k | CPU, CUDA, ROCm, Metal |
| Speech | [`chatterbox-turbo-clone`](docs/models/chatterbox-turbo.md) | f32, bf16, f16, q8_0, q4_k | CPU, CUDA; Metal (iPhone) |
| Speech | [`drama`](docs/models/drama.md) | iq3_xxs | CPU, CUDA, ROCm, Metal |
| Speech | [`kitten-tts-2-gguf`](docs/models/kittentts.md) | q8_0, ternary | CPU, CUDA, ROCm, Metal |
| Speech | [`kitten-tts-2-mini`](docs/models/kittentts.md) | f32, int8, int4 | CPU, CUDA (Linux) |
| Speech | [`kitten-tts-2-nano`](docs/models/kittentts.md) | f32, int8, int4 | CPU, CUDA (Linux) |
| Speech | [`kitten-tts-2-pico`](docs/models/kittentts.md) | f32, int8, int4 | CPU, CUDA (Linux) |
| Speech | [`kitten-tts-micro-0.8`](docs/models/kittentts.md) | f32, int8 | CPU, CUDA (Linux) |
| Speech | [`kitten-tts-mini-0.8`](docs/models/kittentts.md) | f32, int8 | CPU, CUDA (Linux) |
| Speech | [`kitten-tts-nano-0.8`](docs/models/kittentts.md) | f32, int8 | CPU, CUDA (Linux) |
| Speech | [`kokoro`](docs/models/kokoro.md) | f32, bf16, f16, q4_k, f32-multilingual | CPU, CUDA, ROCm, Metal |
| Speech | [`kyutai`](docs/models/kyutai.md) | bf16 | CPU |
| Speech | [`mithi`](docs/models/mithi.md) | f32 | CPU, CUDA, ROCm |
| Speech | [`omnivoice`](docs/models/omnivoice.md) | q8_0 | CPU, CUDA, ROCm, Metal |
| Speech | [`pokka-mini`](docs/models/pokka-mini.md) | f32, f16, q8_0 | CPU, CUDA, ROCm, Metal |
| Speech | [`qwen3-tts-base`](docs/models/qwen3-tts.md) | f32, bf16, f16, q8_0, q4_k | CPU, CUDA, ROCm, Metal |
| Speech | [`qwen3-tts-base-1.7b`](docs/models/qwen3-tts.md#17b-base) | f32, bf16, f16, q8_0, q4_k | CPU, CUDA, ROCm, Metal |
| Speech | [`qwen3-tts-custom`](docs/models/qwen3-tts.md) | f32, bf16, f16, q8_0, q4_k | CPU, CUDA, ROCm, Metal |
| Speech | [`qwen3-tts-custom-1.7b`](docs/models/qwen3-tts.md#17b-customvoice) | f32, bf16, f16, q8_0, q4_k | CPU, CUDA, ROCm, Metal |
| Speech | [`qwen3-tts-design-1.7b`](docs/models/qwen3-tts.md#17b-voicedesign) | f32, bf16, f16, q8_0, q4_k | CPU, CUDA, ROCm, Metal |
| Speech | [`sano`](docs/models/sano.md) | f32 | CPU, CUDA, ROCm |
| Speech | [`supertonic-3`](docs/models/supertonic-3.md) | f32 | CPU, CUDA, ROCm, Metal |
| Speech | [`vieneu-v3-turbo`](docs/models/vieneu.md) | int8, bf16 | CPU, CUDA, ROCm |
| Speech | [`voxcpm2`](docs/models/voxcpm2.md) | f32, bf16, f16, q8_0 | CPU, CUDA, ROCm, Metal |
| Speech | [`zonos3-mini`](docs/models/zonos3.md) | f32, bf16, f16, q8_0, q4_0 | CPU, CUDA, ROCm, Metal |
| Transcription | [`cohere-transcribe-2.0`](docs/models/cohere-transcribe.md) | bf16, q8_0, q4_k | CPU, CUDA, ROCm, Metal |
| Transcription | [`cohere-transcribe-2.0-nano`](docs/models/cohere-transcribe.md) | bf16, q8_0, q4_k | CPU, CUDA, ROCm, Metal |
| Transcription | [`indic-conformer`](docs/models/indicconformer.md) | f32, bf16, f16, q8_0, q4_k | CPU, CUDA, ROCm, Metal |
| Transcription | [`indic-conformer-nemo-hi`](docs/models/indicconformer.md) | f32 | CPU |
| Transcription | [`kitten-asr-medium-enhanced`](docs/models/kittenasr.md) | bf16, int4, int8 | CPU, CUDA, ROCm, Metal |
| Transcription | [`kitten-asr-small-enhanced`](docs/models/kittenasr.md) | bf16, int4, int8 | CPU, CUDA, ROCm, Metal |
| Transcription | [`kitten-asr-tiny`](docs/models/kittenasr.md) | bf16, int4, int8 | CPU, CUDA, ROCm, Metal |
| Transcription | [`nemotron-3.5-asr-streaming`](docs/models/nemotron-asr.md) | f32, bf16, f16, q8_0 | CPU, CUDA, ROCm, Metal |
| Transcription | [`moonshine-streaming-tiny`, `-small`, `-medium`](docs/models/moonshine.md) | f32, bf16, f16, q8_0 | CPU, CUDA, ROCm, Metal |
| Transcription | [`parakeet`](docs/models/parakeet.md) | f32, bf16, f16, q8_0, q4_k | CPU, CUDA, ROCm, Metal |
| Transcription | [`parakeet-ultra`](docs/models/parakeet.md#parakeet-ultra) | f32, bf16, f16, q8_0, q4_k | CPU, CUDA, ROCm, Metal |
| Alignment | [`qwen3-forced-aligner`](docs/models/qwen3-forced-aligner.md) | bf16, f32, f16, q8_0 | CPU, CUDA, ROCm (Linux x86-64), Metal |
| Transcription | [`qwen3-asr`](docs/models/qwen3-asr.md) | f32, bf16, f16, q8_0, q4_k | CPU, CUDA, ROCm, Metal |
| Transcription | [`tinyasr`](docs/models/tinyasr.md) | int4, f32, bf16, f16, q8_0, q4_k | CPU (Linux, macOS, Windows, Android, iPhone), CUDA (x86-64 Linux, Windows), ROCm (x86-64 Linux), Metal |
| Transcription | [`whisper-large-v3-turbo`](docs/models/whisper.md) | f32, bf16, f16, q8_0, q4_k | CPU, CUDA, ROCm, Metal |
| Transcription | [`whisper-base`, `-small`, `-large-v3`](docs/models/whisper.md) | f32, bf16, f16, q8_0, q4_k | CPU, CUDA, ROCm, Metal |
| Turn detection | [`smart-turn`](docs/models/smart-turn.md) | f32 | CPU, CUDA and ROCm (Linux x86-64), Metal (macOS) |
| Sound classification | [`ast-audioset`](docs/models/ast.md) | f32, f16, bf16, q8_0 | CPU, CUDA (Linux, Windows), ROCm, Metal |
| Diarization | [`nemotron-3-diarization`](docs/models/nemotron-diar.md) | f32, bf16, f16, q8_0 | CPU, CUDA (Linux x86-64, Windows), ROCm (Linux x86-64), Metal |
| Diarization | [`pyannote-community-1`](docs/models/pyannote.md) | f32, f16, bf16 | CPU, CUDA (Linux, Windows), ROCm (Linux), Metal |
| Diarization | [`wespeaker-resnet34-lm`](docs/models/wespeaker.md#diarization) | f32, f16, bf16 | CPU, CUDA (Linux, Windows) |
| Speaker embedding | [`wespeaker-resnet34-lm`](docs/models/wespeaker.md) | f32, f16, bf16 | CPU, CUDA (Linux, Windows), ROCm (Linux), Metal |
| Background removal | [`birefnet-lite`](docs/models/birefnet.md) | f32, f16 | CPU (Linux x86-64 and ARM64, Windows, Mac), CUDA (Linux x86-64, Windows), ROCm, Metal |
| Image | [`flux`](docs/models/flux.md) | f32, bf16, f16, q8_0, q4_k | CPU, CUDA, ROCm, Metal |
| Image | [`flux2`](docs/models/flux2.md) | f32, bf16, f16, fp8, nvfp4, q8_0, q6_k, q5_k, q5_1, q5_0, q4_k, q4_1, q4_0, q3_k, q2_k | CPU, CUDA, ROCm, Metal |
| Image | [`z-image`](docs/models/z-image.md) | f32, bf16, f16, q8_0, q4_k | CPU, CUDA, ROCm, Metal |
| Image | [`moss-image`](docs/models/moss-image.md) | f32, bf16, f16, q8_0, q4_k | CUDA, ROCm, Metal (macOS and iPhone), CPU (Linux, Windows, macOS, Android) |
| Image | [`ideogram-4.6-dev`](docs/models/ideogram.md) | bf16, fp8, q8_0, q4_k | CPU, CUDA, ROCm (Linux x86-64); other platforms not yet run |
| Image | [`minimax-h3-image`](docs/models/minimax-h3.md) † | f32, bf16, f16, q8_0, q4_k | CPU, CUDA, ROCm |
| Image | [`qwen-image-2.1`](docs/models/qwen-image.md) | f32, bf16, f16, q8_0, q4_k | CPU, CUDA, ROCm, Metal |
| Image | [`qwen-image-2.1-turbo`](docs/models/qwen-image.md#turbo) | f32, bf16, f16, q8_0, q4_k | CPU (Linux, Windows, Android, macOS), CUDA (x86-64 Linux, Windows), ROCm (x86-64 Linux), Metal |
| Music | [`ace-step`](docs/models/ace-step.md) | f32, bf16, f16, q8_0 | CPU (Linux x86-64, Windows x64, macOS), CUDA (Linux x86-64), ROCm (Linux x86-64), Metal (macOS) |
| Upscaling | [`real-esrgan`](docs/models/real-esrgan.md) | f16, f32 | CPU (Linux, Windows, Android, macOS), CUDA (x86-64 Linux, Windows), ROCm (x86-64 Linux), Metal (macOS, iPhone) |
| Video | [`ltx-2.5`](docs/models/ltx.md) | f32, bf16, f16, q8_0, q4_k | CPU, CUDA, ROCm, Metal (`q4_k` only) |
| Video | [`ltx-2.5-distilled`](docs/models/ltx.md#fast-version-distilled) | bf16, q8_0 | CPU (Linux, Windows), CUDA, ROCm |
| Video | [`wan2.2-ti2v-5b`](docs/models/wan.md) | mixed, bf16, f16, f32, q8_0, q4_k | CPU, CUDA, ROCm, Metal |
| Video | [`wan2.1-t2v-1.3b`](docs/models/wan21.md) | mixed, bf16, f16, f32, q8_0, q4_k | CPU, CUDA, ROCm, Metal |

† Requires [local model setup](docs/build.md#model-builds).

## HTTP API

Start the server, then pull each model before its first request. The image and video examples use `jq`.

```sh
multimodal serve
```

```sh
multimodal pull kokoro
multimodal pull whisper-large-v3-turbo
```

Speech:

```sh
curl -fsS http://127.0.0.1:8000/v1/audio/speech \
  -H 'Content-Type: application/json' \
  -d '{"model":"kokoro","input":"Hello","voice":"af_heart","response_format":"wav"}' \
  -o hello.wav
```

Streaming speech as server-sent events:

```sh
curl -fsSN http://127.0.0.1:8000/v1/audio/speech \
  -H 'Content-Type: application/json' \
  -d '{"model":"kokoro","input":"Hello","response_format":"pcm","stream":true,"stream_format":"sse"}'
```

Transcription:

```sh
curl -fsS http://127.0.0.1:8000/v1/audio/transcriptions \
  -F model=whisper-large-v3-turbo -F file=@hello.wav
```

Image:

```sh
multimodal pull qwen-image-2.1
curl -fsS http://127.0.0.1:8000/v1/images/generations \
  -H 'Content-Type: application/json' \
  -d '{"model":"qwen-image-2.1","prompt":"A red kite over a grassy field","seed":42}' \
  | jq -r .image_b64 | base64 -d > kite.png
```

Video:

```bash
multimodal pull wan2.2-ti2v-5b
curl -fsS http://127.0.0.1:8000/v1/clips \
  -H 'Content-Type: application/json' \
  -d '{"model":"wan2.2-ti2v-5b","prompt":"A red paper kite with a long ribbon tail sways in a deep blue sky above a wide grassy field. Realistic documentary footage, natural colours, soft light.","seed":42}' \
  | jq -r .video_b64 | base64 -d > kite.mp4
```

See the [HTTP API reference](docs/server.md) for every route, field and streaming format.

## Documentation

[Install](docs/install.md) · [Hardware guides](#run-on-your-hardware) · [CLI reference](docs/cli.md) · [HTTP API](docs/server.md) · [Local page](docs/ui.md) · [Build from source](docs/build.md) · [Benchmarks](docs/benchmarks.md) · [Licences](docs/licences.md) · [Third-party notices](NOTICE) · [Contributing](CONTRIBUTING.md)

## Roadmap

- NPU acceleration on phones and GPU acceleration on Android
- Vulkan and OpenCL backends
- Video editing
- Faster, smaller builds of the current models
- More model families

## Acknowledgements

Multimodal.cpp builds on these projects. See [NOTICE](NOTICE) and [Licences](docs/licences.md) for their licences.

[ggml](https://github.com/ggml-org/ggml) · [llama.cpp](https://github.com/ggml-org/llama.cpp) · [whisper.cpp](https://github.com/ggml-org/whisper.cpp) · [audio.cpp](https://github.com/0xShug0/audio.cpp) · [edge-dit.cpp](https://github.com/THU-MIG/edge-dit.cpp) · [stable-diffusion.cpp](https://github.com/leejet/stable-diffusion.cpp) · [speech.cpp](https://github.com/nyosegawa/speech.cpp) · [qwentts.cpp](https://github.com/ServeurpersoCom/qwentts.cpp) · [kitten-inference](https://github.com/KittenML/kitten-inference) · [ONNX Runtime](https://github.com/microsoft/onnxruntime) · [eSpeak NG](https://github.com/espeak-ng/espeak-ng) · [FFmpeg](https://ffmpeg.org) · [go-ios](https://github.com/danielpaulus/go-ios)

## Star History

<a href="https://www.star-history.com/?repos=kittenml%2Fmultimodal.cpp&type=date&legend=top-left">
 <picture>
   <source media="(prefers-color-scheme: dark)" srcset="https://api.star-history.com/chart?repos=kittenml/multimodal.cpp&type=date&theme=dark&legend=top-left" />
   <source media="(prefers-color-scheme: light)" srcset="https://api.star-history.com/chart?repos=kittenml/multimodal.cpp&type=date&legend=top-left" />
   <img alt="Star History Chart" src="https://api.star-history.com/chart?repos=kittenml/multimodal.cpp&type=date&legend=top-left" />
 </picture>
</a>
