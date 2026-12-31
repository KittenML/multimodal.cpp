# Sano text-to-speech

Sano turns English text into speech.

## Models

| Model | Weights | Voice | Licence |
| --- | --- | --- | --- |
| `sano` (Amy pack) | `f32` on CPU and AMD GPUs, `f16` on NVIDIA | `amy` | [GPL-3.0 build](../licences.md) |

## Run it

Pull the model, then start [`multimodal serve`](../server.md) in another terminal for the HTTP examples.

```sh
multimodal pull sano --device cpu
multimodal serve --device cpu
```

### Text to speech

The Linux x86-64 pack reads English text.

CLI:

```sh
multimodal run sano 'Hello there.' --device cpu -o speech.wav
```

HTTP:

```sh
curl -fsS http://127.0.0.1:8000/v1/audio/speech \
  -H 'Content-Type: application/json' \
  -d '{"model":"sano","input":"Hello there.","response_format":"wav"}' \
  -o speech.wav
```

### Preset voice

Set the voice to `amy` to use the included English voice.

CLI:

```sh
multimodal run sano 'Hello there.' --voice amy --device cpu -o speech.wav
```

HTTP:

```sh
curl -fsS http://127.0.0.1:8000/v1/audio/speech \
  -H 'Content-Type: application/json' \
  -d '{"model":"sano","input":"Hello there.","voice":"amy","response_format":"wav"}' \
  -o speech.wav
```

### Speed

The CPU pack supports speed adjustment. CUDA uses speed 1.0.

CLI:

```sh
multimodal run sano 'A little slower.' --device cpu --set speed=0.9 -o speech.wav
```

HTTP:

```sh
curl -fsS http://127.0.0.1:8000/v1/audio/speech \
  -H 'Content-Type: application/json' \
  -d '{"model":"sano","input":"A little slower.","speed":0.9,"response_format":"wav"}' \
  -o speech.wav
```

### Streaming

The Linux CPU pack streams raw 22.05 kHz PCM.

CLI:

```sh
multimodal run sano 'Hello there. How are you today?' --device cpu --stream -o amy.pcm
```

HTTP:

```sh
curl -fsSN http://127.0.0.1:8000/v1/audio/speech \
  -H 'Content-Type: application/json' \
  -d '{"model":"sano","input":"Hello there. How are you today?","stream":true,"response_format":"pcm"}' \
  -o amy.pcm
```

### Several requests at once

On NVIDIA GPUs, `multimodal serve` speaks up to 16 requests at the same time and lets further ones wait.

- Send them in parallel; there is nothing to set.
- It takes no more GPU memory than one request after another.
- Each answer is the same as when it is spoken alone.

## Precision and memory

The Amy pack uses `f32` weights on CPU and AMD GPUs and `f16` weights on NVIDIA. Peak memory depends on the backend and text length.

## Sano notes

Sano is a GPL-3.0 build. Release packages include eSpeak NG. A [source build](../build.md#development-builds) on Linux uses the system's (`sudo apt-get install libespeak-ng1`).
