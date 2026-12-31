# VieNeu V3 Turbo text-to-speech

VieNeu V3 Turbo turns Vietnamese text, also mixed with English, into speech.

## Models

| Model | Weights |
| --- | --- |
| `vieneu-v3-turbo` | `bf16` with CUDA and ROCm, `int8` on a CPU |
| `vieneu-v3-turbo:bf16` | `bf16`, also on CPUs and phones |
| `vieneu-v3-turbo:int8` | `int8` on the CPU, also on a computer with a GPU |

| Pack | Runs on |
| --- | --- |
| CPU | x86-64 Linux and Windows, ARM64 Linux (an Armv8.2 CPU with dot-product), Apple silicon Macs, Android phones |
| CUDA | x86-64 Linux and Windows |
| ROCm | x86-64 Linux |

## Run it

| Needs | Requirement |
| --- | --- |
| CUDA | Compute capability 8.0 or newer on Linux, 8.9 or newer (GeForce RTX 40 series) on Windows |
| ROCm | RDNA3, RDNA3.5, or RDNA4 |
| Linux | glibc 2.39 or newer (Ubuntu 24.04 has it) |

With an older GPU the model runs on the CPU.

Pull the model, then start [`multimodal serve`](../server.md) in another terminal for the HTTP examples.

```sh
multimodal pull vieneu-v3-turbo
multimodal serve
```

### Text to speech

Send Vietnamese text to generate a WAV.

CLI:

```sh
multimodal run vieneu-v3-turbo 'Xin chào, hôm nay trời rất đẹp.' -o speech.wav
```

HTTP:

```sh
curl -fsS http://127.0.0.1:8000/v1/audio/speech \
  -H 'Content-Type: application/json' \
  -d '{"model":"vieneu-v3-turbo","input":"Xin chào, hôm nay trời rất đẹp.","response_format":"wav"}' \
  -o speech.wav
```

### Preset voices

Choose a voice such as Hải Đăng. The voices are the same on every platform.

CLI:

```sh
multimodal run vieneu-v3-turbo 'Xin chào, hôm nay trời rất đẹp.' --voice 'Hải Đăng' -o speech.wav
```

HTTP:

```sh
curl -fsS http://127.0.0.1:8000/v1/audio/speech \
  -H 'Content-Type: application/json' \
  -d '{"model":"vieneu-v3-turbo","input":"Xin chào, hôm nay trời rất đẹp.","voice":"Hải Đăng","response_format":"wav"}' \
  -o speech.wav
```

### Languages

The same prompt can mix Vietnamese and English.

CLI:

```sh
multimodal run vieneu-v3-turbo 'Xin chào. Today is a good day.' --voice 'Hải Đăng' -o speech.wav
```

HTTP:

```sh
curl -fsS http://127.0.0.1:8000/v1/audio/speech \
  -H 'Content-Type: application/json' \
  -d '{"model":"vieneu-v3-turbo","input":"Xin chào. Today is a good day.","voice":"Hải Đăng","response_format":"wav"}' \
  -o speech.wav
```

### Expression tags

Put cues such as `[cười]` in the text.

CLI:

```sh
multimodal run vieneu-v3-turbo '[cười] Xin chào.' --voice 'Hải Đăng' -o speech.wav
```

HTTP:

```sh
curl -fsS http://127.0.0.1:8000/v1/audio/speech \
  -H 'Content-Type: application/json' \
  -d '{"model":"vieneu-v3-turbo","input":"[cười] Xin chào.","voice":"Hải Đăng","response_format":"wav"}' \
  -o speech.wav
```

### Streaming

Request raw 48 kHz PCM as the model generates speech.

CLI:

```sh
multimodal run vieneu-v3-turbo 'Xin chào. Hôm nay trời rất đẹp.' --voice 'Hải Đăng' --stream -o speech.pcm
```

HTTP:

```sh
curl -fsSN http://127.0.0.1:8000/v1/audio/speech \
  -H 'Content-Type: application/json' \
  -d '{"model":"vieneu-v3-turbo","input":"Xin chào. Hôm nay trời rất đẹp.","voice":"Hải Đăng","stream":true,"response_format":"pcm"}' \
  -o speech.pcm
```

### Several requests at once

| `multimodal serve` on | Requests at once |
| --- | --- |
| NVIDIA GPUs | Up to 16 |
| AMD GPUs | Up to 64 |

- Further requests wait. Send them in parallel; there is nothing to set.
- It takes no more GPU memory than one request after another.
- With the same `seed` the speech is the same as when it is spoken alone.
- On AMD, the pauses between the sentences of a long text can differ by some tenths of a second.

## Precisions and memory

- CUDA and ROCm use `bf16`.
- A CPU uses `int8` by default: the same model with dynamic `int8` weights in the acoustic decoder.
- `vieneu-v3-turbo:bf16` also runs on x86-64 CPUs, ARM64 Linux CPUs, Apple silicon Macs and Android phones, about as fast as `int8` for one request at a time.
- A `bf16` pull is about 1.05 GB on CPU and GPU alike, because it holds the CPU pack as well as both GPU packs.
- Peak memory depends on the backend and text length.
