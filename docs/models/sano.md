# Sano text-to-speech

Sano turns text into speech.

## Models

| Model | Weights | Voice | Licence |
| --- | --- | --- | --- |
| `sano` (Amy pack) | `f32` on CPU and AMD GPUs, `f16` on NVIDIA | `amy` | [GPL-3.0 build](../licences.md) |

## Run it

For the default Amy voice, pull `sano`. Start [`multimodal serve`](../server.md) in another terminal for the HTTP examples.

```sh
multimodal pull sano --device cpu
multimodal serve --device cpu
```

### Text to speech

The default Amy pack reads English text.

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

### Choose a voice

Amy is the default for `sano` and `sano-amy`. Run `multimodal show sano`, call `GET /v1/audio/voices?model=sano`, or open the Playground voice picker to see voices, devices, licences and pending coverage.

On Linux x86-64 CPU, use `--voice` to download `amy-1p1m`, `amy-1p8m`, `hfc`, or `kristin` for English, `id` for Indonesian, or `vi` for Vietnamese. Their voice licences are unverified.

```sh
multimodal pull sano --voice hfc --device cpu
multimodal run sano 'Hello there.' --voice hfc --device cpu -o speech.wav
```

HTTP:

```sh
curl -fsS http://127.0.0.1:8000/v1/audio/speech \
  -H 'Content-Type: application/json' \
  -d '{"model":"sano","input":"Hello there.","voice":"hfc","response_format":"wav"}' \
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
