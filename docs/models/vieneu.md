# VieNeu V3 Turbo

## Run it

CUDA requires compute capability 8.0 or newer. ROCm requires RDNA3, RDNA3.5, or RDNA4. On other GPUs, use `--device cpu`. On Linux this model needs glibc 2.39 or newer (Ubuntu 24.04 has it).

Pull the model, then start [`multimodal serve`](../server.md) in another terminal for the HTTP examples.

```sh
multimodal pull vieneu-v3-turbo
multimodal serve
```

### Text to speech

Send Vietnamese text to generate a WAV.

```sh
multimodal run vieneu-v3-turbo 'Xin chào, hôm nay trời rất đẹp.' -o speech.wav
```

```sh
curl -fsS http://127.0.0.1:8000/v1/audio/speech \
  -H 'Content-Type: application/json' \
  -d '{"model":"vieneu-v3-turbo","input":"Xin chào, hôm nay trời rất đẹp.","response_format":"wav"}' \
  -o speech.wav
```

### Preset voices

Choose a voice such as Hải Đăng on Linux x86-64 CPU, CUDA or ROCm, Windows x86-64 CPU, a Linux ARM64 CPU or an Android phone.

```sh
multimodal run vieneu-v3-turbo 'Xin chào, hôm nay trời rất đẹp.' --voice 'Hải Đăng' -o speech.wav
```

```sh
curl -fsS http://127.0.0.1:8000/v1/audio/speech \
  -H 'Content-Type: application/json' \
  -d '{"model":"vieneu-v3-turbo","input":"Xin chào, hôm nay trời rất đẹp.","voice":"Hải Đăng","response_format":"wav"}' \
  -o speech.wav
```

### Languages

The CPU pack on Linux and Android accepts Vietnamese and English in the same prompt.

```sh
multimodal run vieneu-v3-turbo 'Xin chào. Today is a good day.' --voice 'Hải Đăng' -o speech.wav
```

```sh
curl -fsS http://127.0.0.1:8000/v1/audio/speech \
  -H 'Content-Type: application/json' \
  -d '{"model":"vieneu-v3-turbo","input":"Xin chào. Today is a good day.","voice":"Hải Đăng","response_format":"wav"}' \
  -o speech.wav
```

### Expression tags

Put cues such as `[cười]` in the text on a Linux or Android CPU.

```sh
multimodal run vieneu-v3-turbo '[cười] Xin chào.' --voice 'Hải Đăng' -o speech.wav
```

```sh
curl -fsS http://127.0.0.1:8000/v1/audio/speech \
  -H 'Content-Type: application/json' \
  -d '{"model":"vieneu-v3-turbo","input":"[cười] Xin chào.","voice":"Hải Đăng","response_format":"wav"}' \
  -o speech.wav
```

### Streaming

On a Linux or Android CPU, request raw 48 kHz PCM as the model generates speech.

```sh
multimodal run vieneu-v3-turbo 'Xin chào. Hôm nay trời rất đẹp.' --voice 'Hải Đăng' --stream -o speech.pcm
```

```sh
curl -fsSN http://127.0.0.1:8000/v1/audio/speech \
  -H 'Content-Type: application/json' \
  -d '{"model":"vieneu-v3-turbo","input":"Xin chào. Hôm nay trời rất đẹp.","voice":"Hải Đăng","stream":true,"response_format":"pcm"}' \
  -o speech.pcm
```

### Several requests at once

`multimodal serve` speaks up to 16 requests at the same time on NVIDIA GPUs and up to 64 on AMD GPUs, and lets further ones wait. Send them in parallel; there is nothing to set. It takes no more GPU memory than one request after another, and with the same `seed` the speech is the same as when it is spoken alone. On AMD, the pauses between the sentences of a long text can differ by some tenths of a second.

## Precisions and memory

CUDA and ROCm use `bf16`. A CPU uses `int8` by default: the same model with dynamic `int8` weights in the acoustic decoder. `vieneu-v3-turbo:bf16` also runs on x86-64 and ARM64 Linux CPUs, about as fast as `int8` for one request at a time. A `bf16` pull is about 1.05 GB on CPU and GPU alike, because it holds the CPU pack as well as both GPU packs. Peak memory depends on the backend and text length.

The CPU pack runs on x86-64 Linux and Windows, on ARM64 Linux (an Armv8.2 CPU with dot-product, such as a Raspberry Pi 5) and on Android phones, and the GPU packs on x86-64 Linux. On Arm64 macOS, `multimodal` refuses VieNeu before it downloads anything.
