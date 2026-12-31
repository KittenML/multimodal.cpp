# Sano text-to-speech

## Run it

Pull the model, then start [`multimodal serve`](../server.md) in another terminal for the HTTP examples.

```sh
multimodal pull sano --device cpu
multimodal serve --device cpu
```

### Text to speech

The Linux x86-64 pack reads English text.

```sh
multimodal run sano 'Hello there.' --device cpu -o speech.wav
```

```sh
curl -fsS http://127.0.0.1:8000/v1/audio/speech \
  -H 'Content-Type: application/json' \
  -d '{"model":"sano","input":"Hello there.","response_format":"wav"}' \
  -o speech.wav
```

### Preset voice

Set the voice to `amy` to use the included English voice.

```sh
multimodal run sano 'Hello there.' --voice amy --device cpu -o speech.wav
```

```sh
curl -fsS http://127.0.0.1:8000/v1/audio/speech \
  -H 'Content-Type: application/json' \
  -d '{"model":"sano","input":"Hello there.","voice":"amy","response_format":"wav"}' \
  -o speech.wav
```

### Speed

The CPU pack supports speed adjustment. CUDA uses speed 1.0.

```sh
multimodal run sano 'A little slower.' --device cpu --set speed=0.9 -o speech.wav
```

```sh
curl -fsS http://127.0.0.1:8000/v1/audio/speech \
  -H 'Content-Type: application/json' \
  -d '{"model":"sano","input":"A little slower.","speed":0.9,"device":"cpu","response_format":"wav"}' \
  -o speech.wav
```

### Streaming

The Linux CPU pack streams raw 22.05 kHz PCM.

```sh
multimodal run sano 'Hello there. How are you today?' --device cpu --stream -o amy.pcm
```

```sh
curl -fsSN http://127.0.0.1:8000/v1/audio/speech \
  -H 'Content-Type: application/json' \
  -d '{"model":"sano","input":"Hello there. How are you today?","stream":true,"response_format":"pcm"}' \
  -o amy.pcm
```

### Several requests at once

On NVIDIA GPUs, `multimodal serve` speaks up to 16 requests at the same time; further ones wait. Send them in parallel.

## Precision and memory

The Amy pack uses `f32` weights on CPU and AMD GPUs and `f16` weights on NVIDIA. It takes about 0.2 GB on a CPU and 2 GB on a GPU.

Sano is a [GPL-3.0 build](../licences.md). A [source build](../build.md#development-builds) on Linux needs eSpeak NG (`sudo apt-get install libespeak-ng1`).
