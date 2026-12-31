# KittenTTS text-to-speech

KittenTTS turns text into speech.

## Models

| Model | Precisions | Pack |
| --- | --- | --- |
| `kitten-tts-2-gguf` | `q8_0`, `ternary` | GGUF |
| `kitten-tts-2-mini`, `kitten-tts-2-nano`, `kitten-tts-2-pico` | `f32`, `int8` (default), `int4` | Compact |
| `kitten-tts-mini-0.8`, `kitten-tts-micro-0.8`, `kitten-tts-nano-0.8` | `f32` (default), `int8` | Compact |

- Use a compact pack for short English text.
- Use the GGUF pack for KittenTTS 2.
- `ternary` runs on Linux, Windows, macOS, Android and iPhone.
- `ternary` is the default on supported NVIDIA and AMD GPUs, except [the newest on Windows](#streaming).

To choose a precision, add it after the model name:

```sh
multimodal run kitten-tts-nano-0.8:int8 'Hello from KittenTTS.' -o nano.wav
```

For KittenTTS 2 Mini, Nano and Pico:

- `int8` and `int4` make the download smaller.
- Speed and memory are the same as with `f32`.
- `int4` sounds further from `f32` than `int8` does.

## Run it

Pull a model. For the HTTP examples, start [`multimodal serve`](../server.md) in another terminal.

```sh
multimodal pull kitten-tts-nano-0.8
multimodal pull kitten-tts-2-mini
multimodal pull kitten-tts-2-gguf:q8_0
multimodal serve
```

### Text to speech

- Use any compact model from the table above to run that checkpoint.
- The compact CUDA pack also accepts `--device cpu`.

CLI:

```sh
multimodal run kitten-tts-nano-0.8 'Hello from KittenTTS.' -o nano.wav
multimodal run kitten-tts-2-mini 'Hello from KittenTTS.' -o mini.wav
multimodal run kitten-tts-2-gguf:q8_0 'Hello from KittenTTS.' -o kitten.wav
```

HTTP:

```sh
curl -fsS http://127.0.0.1:8000/v1/audio/speech \
  -H 'Content-Type: application/json' \
  -d '{"model":"kitten-tts-nano-0.8","input":"Hello from KittenTTS.","response_format":"wav"}' \
  -o nano.wav
curl -fsS http://127.0.0.1:8000/v1/audio/speech \
  -H 'Content-Type: application/json' \
  -d '{"model":"kitten-tts-2-mini","input":"Hello from KittenTTS.","response_format":"wav"}' \
  -o mini.wav
curl -fsS http://127.0.0.1:8000/v1/audio/speech \
  -H 'Content-Type: application/json' \
  -d '{"model":"kitten-tts-2-gguf:q8_0","input":"Hello from KittenTTS.","response_format":"wav"}' \
  -o kitten.wav
```

### Preset voices

| Pack | Voices | Default |
| --- | --- | --- |
| KittenTTS 2 GGUF | 115 voices, the same for `q8_0` and `ternary` | Bruno |
| 0.8 models | Bella, Jasper, Luna, Bruno, Rosie, Hugo, Kiki, Leo | |

`multimodal show kitten-tts-2-gguf` lists the 115 voices.

CLI:

```sh
multimodal run kitten-tts-2-gguf:q8_0 'Hello from KittenTTS.' --voice Bruno -o kitten.wav
multimodal run kitten-tts-2-gguf:ternary 'Hello from KittenTTS.' --voice Willow -o willow.wav
multimodal run kitten-tts-nano-0.8 'Hello from KittenTTS.' --voice Jasper -o nano.wav
```

HTTP:

```sh
curl -fsS http://127.0.0.1:8000/v1/audio/speech \
  -H 'Content-Type: application/json' \
  -d '{"model":"kitten-tts-2-gguf:q8_0","input":"Hello from KittenTTS.","voice":"Bruno","response_format":"wav"}' \
  -o kitten.wav
curl -fsS http://127.0.0.1:8000/v1/audio/speech \
  -H 'Content-Type: application/json' \
  -d '{"model":"kitten-tts-nano-0.8","input":"Hello from KittenTTS.","voice":"Jasper","response_format":"wav"}' \
  -o nano.wav
```

### Speed

The compact 0.8 and KittenTTS 2 packs accept a speed multiplier on Linux x86-64 and ARM64 CPU.

CLI:

```sh
multimodal run kitten-tts-nano-0.8 'Hello from KittenTTS.' --set speed=0.9 -o nano.wav
multimodal run kitten-tts-2-mini 'Hello from KittenTTS.' --set speed=0.9 -o mini.wav
```

HTTP:

```sh
curl -fsS http://127.0.0.1:8000/v1/audio/speech \
  -H 'Content-Type: application/json' \
  -d '{"model":"kitten-tts-nano-0.8","input":"Hello from KittenTTS.","speed":0.9,"response_format":"wav"}' \
  -o nano.wav
curl -fsS http://127.0.0.1:8000/v1/audio/speech \
  -H 'Content-Type: application/json' \
  -d '{"model":"kitten-tts-2-mini","input":"Hello from KittenTTS.","speed":0.9,"response_format":"wav"}' \
  -o mini.wav
```

### Streaming

- Model: `kitten-tts-2-gguf:ternary`.
- Output: raw 24 kHz PCM.
- Platforms: Linux, Windows, macOS, Android and iPhone.
- Devices: CPU and supported GPUs (CUDA, ROCm on Linux, and Metal).

GPU requirements:

| Backend | Needs |
| --- | --- |
| CUDA | Compute capability 7.5 or newer (8.9 on Windows) |
| ROCm | A supported Radeon RX 7000 or 9000 GPU |

On Windows, GPUs newer than 8.9, such as GeForce RTX 50, default to `q8_0`. `ternary` is not tested on them there, though `kitten-tts-2-gguf:ternary` selects it.

Pull `kitten-tts-2-gguf:ternary`. Start the server on the same device as the CLI example.

CLI:

```sh
multimodal run kitten-tts-2-gguf:ternary 'Hello from KittenTTS.' --device cuda:0 --stream -o kitten.pcm
```

HTTP:

```sh
curl -fsSN http://127.0.0.1:8000/v1/audio/speech \
  -H 'Content-Type: application/json' \
  -d '{"model":"kitten-tts-2-gguf:ternary","input":"Hello from KittenTTS.","stream":true,"response_format":"pcm"}' \
  -o kitten.pcm
```

### Text in pieces

`kitten-tts-2-gguf:ternary` can start speaking before the whole text is there. One example is text that a chat model is still writing.

- Send the pieces over the [speech socket](../server.md#websocket-speech-and-live-transcription).
- Set `"model":"kitten-tts-2-gguf:ternary"`.
- Tried on NVIDIA GPUs, x86-64 and ARM64 CPUs, and Apple silicon Macs.

## Precisions and memory

### Download size and memory

| Pack | Download | Memory |
| --- | --- | --- |
| `kitten-tts-2-gguf` | 3.3 GB | Peak about 8 GB on an Apple silicon Mac (5.5 GB with `--device cpu`) |
| `kitten-tts-2-gguf:ternary` | 2.0 GB | See below |

`kitten-tts-2-gguf:ternary` memory:

| Device | Memory |
| --- | --- |
| NVIDIA card with 10 GB or more | Reserves about 6.5 GB of GPU memory |
| 24 GB AMD card | Reserves about 13 GB of GPU memory |
| GPU with less free memory | Switches to a smaller profile that needs about 4.3 GB |
| x86-64 CPU | Peaks at about 3.3 GB |

Compact packs, peak memory (both fit on 8 GB machines):

| Model | Platform | 20-word sentence | 1,000 characters |
| --- | --- | --- | --- |
| `kitten-tts-nano-0.8` | Linux ARM64 | about 290 MB | about 310 MB |
| `kitten-tts-2-mini` | Linux x86-64 | about 580 MB | about 770 MB |

### Several requests at once

`kitten-tts-2-gguf:ternary` speaks up to 4 requests at the same time on an NVIDIA GPU that it has to itself.

- Extra memory: about 3.5 GB with 4 long texts.
- It is taken only while requests overlap and the card has room.
- It is kept until the model is unloaded or another model needs the card. It is then given back once the requests already started are done.

Requests are served one after another when:

- the card has no room,
- another model is on it, or
- `--max-memory` is under about 12 GB.

### `ternary` and `q8_0` on a CPU

- x86-64, 4 AMD EPYC cores with AVX-512: `ternary` speaks about 1.4 times faster than real time. `q8_0` takes about 3 times as long as the speech lasts.
- Windows: `ternary` is about 5 to 6 times faster than `q8_0`, in about a third of the memory.

| Windows, 4 Intel Xeon cores, 26 seconds of speech | Time | Peak memory |
| --- | --- | --- |
| `ternary` | 25 s | about 3 GB |
| `q8_0` | 140 s | about 8 GB |

### 0.8 precision on a CPU

Which precision is faster depends on the CPU.

| CPU | Use | Why |
| --- | --- | --- |
| AMD with AVX-512 and VNNI (Zen 4 or later) | `int8` | It is faster |
| Intel Xeon with AVX-512 VNNI | `int8` with `--threads 1` | It is faster with one thread. More threads have not been measured there with this version |
| No AVX-512 VNNI, such as AMD Zen 3 and earlier | `int8` only for the smaller download (mini 119 MB against 296 MB) | `int8` takes 1.6 to 1.9 times as long as `f32` |
| Arm64 Linux and Apple silicon | `int8` | About twice as fast as `f32`, with the same download saving |
| Armv8.0, such as the Raspberry Pi 4 | Start with `f32` | It lacks the dot-product instructions that make `int8` fast |

Measured times:

| CPU | Text | Model | `int8` | `f32` |
| --- | --- | --- | --- | --- |
| Ryzen 9 9900X, 4 threads | 11-second sentence | mini | 0.30 s | 0.59 s |
| Intel Cascade Lake, 1 thread | 11-second sentence | mini | 1.7 s | 2.4 s |
| Ryzen 9 5900XT, 4 threads | 14-second passage | nano | 0.77 s | 0.48 s |
| Ryzen 9 5900XT, 4 threads | 14-second passage | mini | 2.2 s | 1.2 s |
| Apple M6 | | nano | 0.16 s | 0.30 s |
| Apple M6 | | mini | 0.38 s | 0.80 s |
| Arm64 Linux, 8 vCPUs | | mini | 0.67 s | 1.30 s |

### CPU threads

| Pack | CPU | Default threads |
| --- | --- | --- |
| Compact | Linux x86-64 | One for each physical core, from 2 to 4 |
| Compact | Other | 2 |
| `kitten-tts-2-gguf:q8_0` | Linux x86-64 | One for each physical core, from 2 to 4 (1 where only one CPU can run them) |
| `kitten-tts-2-gguf:q8_0` | Other | 2 |

- `kitten-tts-2-gguf:ternary` uses one thread for each physical core, up to 8.
- `--threads` overrides the default.
- The [benchmarks](../benchmarks.md) use `multimodal serve --device cpu --threads 8` on a CPU.

## KittenTTS notes

### Input length

Send up to 8,192 UTF-8 bytes per request to compact packs.

### Languages

The compact 0.8 and KittenTTS 2 packs here read English text. Times, prices, fractions, telephone numbers, years and house numbers are read the way they are said:

- `9am` is "nine a.m.".
- In `221B Baker Street` or `flat 4B` the B is a letter.
- Elsewhere `175B` is billions.

CLI:

```sh
multimodal run kitten-tts-nano-0.8 'Good morning.' -o nano.wav
multimodal run kitten-tts-2-mini 'Good morning.' -o mini.wav
```

HTTP:

```sh
curl -fsS http://127.0.0.1:8000/v1/audio/speech \
  -H 'Content-Type: application/json' \
  -d '{"model":"kitten-tts-nano-0.8","input":"Good morning.","response_format":"wav"}' \
  -o nano.wav
curl -fsS http://127.0.0.1:8000/v1/audio/speech \
  -H 'Content-Type: application/json' \
  -d '{"model":"kitten-tts-2-mini","input":"Good morning.","response_format":"wav"}' \
  -o mini.wav
```

### Same audio across thread counts

On an x86-64 CPU:

- `q8_0` gives the same audio at 1, 2, 3, 4 and 8 threads.
- The compact packs do at 2 and 8 threads.
- `ternary` does too, at one seed.

### Build from source

See [development builds](../build.md#development-builds).
