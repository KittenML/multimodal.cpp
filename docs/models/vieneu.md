# VieNeu V3 Turbo text-to-speech

## Run it

It runs on CPUs and on newer NVIDIA and AMD GPUs. On Linux it needs glibc 2.39 or newer, such as Ubuntu 24.04.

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

Choose a voice such as Hải Đăng. `multimodal show vieneu-v3-turbo` lists all 25.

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

The same prompt can mix Vietnamese and English.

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

Put cues such as `[cười]` in the text.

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

Request raw 48 kHz PCM as the model generates speech.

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

`multimodal serve` speaks up to 16 requests at the same time on an NVIDIA GPU, and up to 64 on an AMD GPU; further ones wait. Send them in parallel. On AMD, pauses in a long text can then differ slightly.

## Precisions and memory

Choose a precision with a suffix, such as `vieneu-v3-turbo:bf16`.

| Precision | Runs on | Download | Memory |
| --- | --- | --- | --- |
| `int8` (default on a CPU) | CPU | 0.4 GB | 1.4 GB |
| `bf16` (default on a GPU) | CPU, CUDA, ROCm | 1 GB | 3.6 GB |

| Hardware | Needs |
| --- | --- |
| NVIDIA | Compute capability 8.0 or newer on Linux, 8.9 or newer (RTX 40 series) on Windows |
| AMD, on Linux | RDNA3, RDNA3.5 or RDNA4 |
| CPU | x86-64 Linux and Windows, ARM64 Linux (Armv8.2 with dot-product), Apple silicon Macs and Android phones |

With an older GPU, the model runs on the CPU, as `int8` does on any computer.
