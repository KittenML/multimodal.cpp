# KittenTTS text-to-speech

## Run it

Pull the model, then start [`multimodal serve`](../server.md) in another terminal for the HTTP examples.

```sh
multimodal pull kitten-tts-nano-0.8
multimodal serve
```

### Text to speech

The compact models read short English text and run on small computers. `kitten-tts-2-gguf` is the large one, with 115 voices. All names are in [the table below](#precisions-and-memory).

```sh
multimodal run kitten-tts-nano-0.8 'Hello from KittenTTS.' -o nano.wav
```

```sh
curl -fsS http://127.0.0.1:8000/v1/audio/speech \
  -H 'Content-Type: application/json' \
  -d '{"model":"kitten-tts-nano-0.8","input":"Hello from KittenTTS.","response_format":"wav"}' \
  -o nano.wav
```

### Preset voices

`multimodal show kitten-tts-nano-0.8` lists the voices of a model. KittenTTS 2 GGUF uses Bruno unless you name one.

```sh
multimodal run kitten-tts-nano-0.8 'Hello from KittenTTS.' --voice Jasper -o nano.wav
multimodal run kitten-tts-2-gguf 'Hello from KittenTTS.' --voice Willow -o willow.wav
```

```sh
curl -fsS http://127.0.0.1:8000/v1/audio/speech \
  -H 'Content-Type: application/json' \
  -d '{"model":"kitten-tts-nano-0.8","input":"Hello from KittenTTS.","voice":"Jasper","response_format":"wav"}' \
  -o nano.wav
```

### Speed

The compact models accept a speed multiplier on Linux CPUs.

```sh
multimodal run kitten-tts-nano-0.8 'Hello from KittenTTS.' --set speed=0.9 -o nano.wav
```

```sh
curl -fsS http://127.0.0.1:8000/v1/audio/speech \
  -H 'Content-Type: application/json' \
  -d '{"model":"kitten-tts-nano-0.8","input":"Hello from KittenTTS.","speed":0.9,"response_format":"wav"}' \
  -o nano.wav
```

### Streaming

`kitten-tts-2-gguf:ternary` streams raw 24 kHz PCM on Linux, Windows, macOS, Android and iPhone, on the CPU and supported GPUs. On CUDA it needs compute capability 7.5 or newer (8.9 on Windows), and on ROCm a Radeon RX 7000 or 9000 GPU.

```sh
multimodal run kitten-tts-2-gguf:ternary 'Hello from KittenTTS.' --stream -o kitten.pcm
```

```sh
multimodal pull kitten-tts-2-gguf:ternary
curl -fsSN http://127.0.0.1:8000/v1/audio/speech \
  -H 'Content-Type: application/json' \
  -d '{"model":"kitten-tts-2-gguf:ternary","input":"Hello from KittenTTS.","stream":true,"response_format":"pcm"}' \
  -o kitten.pcm
```

### Text in pieces

`kitten-tts-2-gguf:ternary` can start speaking while a chat model is still writing. Send the pieces over the [speech socket](../server.md#websocket-speech-and-live-transcription).

### Languages

All models here read English. Times, prices, fractions, telephone numbers, years and house numbers are read as they are said: `9am` is "nine a.m.".

## Precisions and memory

Add the precision after the model name to choose it, such as `kitten-tts-nano-0.8:int8`.

| Model | Precisions | Memory on a CPU | On a GPU |
| --- | --- | --- | --- |
| `kitten-tts-nano-0.8`, `kitten-tts-micro-0.8`, `kitten-tts-mini-0.8` | `f32` (default), `int8` | 0.2 to 0.4 GB | about 1 GB |
| `kitten-tts-2-pico`, `kitten-tts-2-nano`, `kitten-tts-2-mini` | `f32`, `int8` (default), `int4` | 0.2 to 0.7 GB | 0.7 to 1.5 GB |
| `kitten-tts-2-gguf` | `q8_0`, a 3.3 GB download | about 6 GB | about 7 GB |
| | `ternary`, a 2.0 GB download | 3.3 GB | 6.5 GB on NVIDIA, 13 GB on AMD, or 4.3 GB where less is free |

- `ternary` is the default of `kitten-tts-2-gguf` on supported NVIDIA and AMD GPUs, except the newest ones on Windows. On a CPU it is several times faster than `q8_0`.
- `int8` is the faster precision of the 0.8 models on newer Arm computers and on CPUs with AVX-512 VNNI, and `f32` elsewhere, such as on a Raspberry Pi 4.
- For KittenTTS 2 Mini, Nano and Pico, `int8` and `int4` only make the download smaller. `int4` sounds further from `f32` than `int8` does.
- On an NVIDIA GPU that it has to itself, `ternary` speaks up to 4 requests at the same time. That takes about 3.5 GB more while long requests overlap, kept until the model unloads.
- `--threads` sets the number of CPU threads.

Send up to 8,192 UTF-8 bytes per request to the compact models. KittenTTS 2 GGUF has its own [licence](../licences.md). [Build from source](../build.md#development-builds)
