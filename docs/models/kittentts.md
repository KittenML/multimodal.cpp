# KittenTTS text-to-speech

## Run it

Pull the model, then start [`multimodal serve`](../server.md) in another terminal for the HTTP examples.

```sh
multimodal pull kitten-tts-nano-0.8
multimodal pull kitten-tts-2-mini
multimodal pull kitten-tts-2-gguf:q8_0
multimodal serve
```

### Text to speech

Use a compact pack for short English text, or the GGUF pack for KittenTTS 2. Substitute another compact model from the table below to use that checkpoint. The compact CUDA pack also accepts `--device cpu`.

```sh
multimodal run kitten-tts-nano-0.8 'Hello from KittenTTS.' -o nano.wav
```

```sh
curl -fsS http://127.0.0.1:8000/v1/audio/speech \
  -H 'Content-Type: application/json' \
  -d '{"model":"kitten-tts-nano-0.8","input":"Hello from KittenTTS.","response_format":"wav"}' \
  -o nano.wav
```

```sh
multimodal run kitten-tts-2-mini 'Hello from KittenTTS.' -o mini.wav
```

```sh
curl -fsS http://127.0.0.1:8000/v1/audio/speech \
  -H 'Content-Type: application/json' \
  -d '{"model":"kitten-tts-2-mini","input":"Hello from KittenTTS.","response_format":"wav"}' \
  -o mini.wav
```

```sh
multimodal run kitten-tts-2-gguf:q8_0 'Hello from KittenTTS.' -o kitten.wav
```

```sh
curl -fsS http://127.0.0.1:8000/v1/audio/speech \
  -H 'Content-Type: application/json' \
  -d '{"model":"kitten-tts-2-gguf:q8_0","input":"Hello from KittenTTS.","response_format":"wav"}' \
  -o kitten.wav
```

### Text in pieces

`kitten-tts-2-gguf:ternary` can start speaking before the whole text is there, for example while a chat model is still writing. Send the pieces over the [speech socket](../server.md#websocket-speech-and-live-transcription) with `"model":"kitten-tts-2-gguf:ternary"`. It was tried on NVIDIA GPUs, x86-64 and ARM64 CPUs, and Apple silicon Macs.

### Preset voices

KittenTTS 2 GGUF defaults to Bruno. `multimodal show kitten-tts-2-gguf` lists the 115 voices; `q8_0` and `ternary` have the same ones. The 0.8 models have Bella, Jasper, Luna, Bruno, Rosie, Hugo, Kiki and Leo.

```sh
multimodal run kitten-tts-2-gguf:q8_0 'Hello from KittenTTS.' --voice Bruno -o kitten.wav
multimodal run kitten-tts-2-gguf:ternary 'Hello from KittenTTS.' --voice Willow -o willow.wav
```

```sh
curl -fsS http://127.0.0.1:8000/v1/audio/speech \
  -H 'Content-Type: application/json' \
  -d '{"model":"kitten-tts-2-gguf:q8_0","input":"Hello from KittenTTS.","voice":"Bruno","response_format":"wav"}' \
  -o kitten.wav
```

```sh
multimodal run kitten-tts-nano-0.8 'Hello from KittenTTS.' --voice Jasper -o nano.wav
```

```sh
curl -fsS http://127.0.0.1:8000/v1/audio/speech \
  -H 'Content-Type: application/json' \
  -d '{"model":"kitten-tts-nano-0.8","input":"Hello from KittenTTS.","voice":"Jasper","response_format":"wav"}' \
  -o nano.wav
```

### Speed

The compact 0.8 and KittenTTS 2 packs accept a speed multiplier on Linux x86-64 and ARM64 CPU.

```sh
multimodal run kitten-tts-nano-0.8 'Hello from KittenTTS.' --set speed=0.9 -o nano.wav
```

```sh
curl -fsS http://127.0.0.1:8000/v1/audio/speech \
  -H 'Content-Type: application/json' \
  -d '{"model":"kitten-tts-nano-0.8","input":"Hello from KittenTTS.","speed":0.9,"response_format":"wav"}' \
  -o nano.wav
```

```sh
multimodal run kitten-tts-2-mini 'Hello from KittenTTS.' --set speed=0.9 -o mini.wav
```

```sh
curl -fsS http://127.0.0.1:8000/v1/audio/speech \
  -H 'Content-Type: application/json' \
  -d '{"model":"kitten-tts-2-mini","input":"Hello from KittenTTS.","speed":0.9,"response_format":"wav"}' \
  -o mini.wav
```

### Languages

The compact 0.8 and KittenTTS 2 packs here read English text. The examples also work with the other compact sizes in the table below.

Times, prices, fractions, telephone numbers, years and house numbers are read the way they are said: `9am` is "nine a.m.", and in `221B Baker Street` or `flat 4B` the B is a letter. Elsewhere `175B` is billions.

```sh
multimodal run kitten-tts-nano-0.8 'Good morning.' -o nano.wav
```

```sh
curl -fsS http://127.0.0.1:8000/v1/audio/speech \
  -H 'Content-Type: application/json' \
  -d '{"model":"kitten-tts-nano-0.8","input":"Good morning.","response_format":"wav"}' \
  -o nano.wav
```

```sh
multimodal run kitten-tts-2-mini 'Good morning.' -o mini.wav
```

```sh
curl -fsS http://127.0.0.1:8000/v1/audio/speech \
  -H 'Content-Type: application/json' \
  -d '{"model":"kitten-tts-2-mini","input":"Good morning.","response_format":"wav"}' \
  -o mini.wav
```

### Streaming

The `ternary` pack streams raw 24 kHz PCM on Linux, Windows, macOS, Android and iPhone, on the CPU and on supported GPUs (CUDA, ROCm on Linux, and Metal). Pull `kitten-tts-2-gguf:ternary` and start the server on the same device as the CLI example. CUDA requires compute capability 7.5 or newer (8.9 on Windows), and ROCm requires a supported Radeon RX 7000 or 9000 GPU. On Windows, GPUs newer than 8.9, such as GeForce RTX 50, default to `q8_0`: `ternary` is not tested on them there, though `kitten-tts-2-gguf:ternary` selects it.

```sh
multimodal run kitten-tts-2-gguf:ternary 'Hello from KittenTTS.' --device cuda:0 --stream -o kitten.pcm
```

```sh
curl -fsSN http://127.0.0.1:8000/v1/audio/speech \
  -H 'Content-Type: application/json' \
  -d '{"model":"kitten-tts-2-gguf:ternary","input":"Hello from KittenTTS.","stream":true,"response_format":"pcm"}' \
  -o kitten.pcm
```

## Precisions and memory

| Model | Precision |
| --- | --- |
| `kitten-tts-2-gguf` | `q8_0`, `ternary` (Linux, Windows, macOS, Android and iPhone; the default on supported NVIDIA and AMD GPUs, except [the newest on Windows](#streaming)) |
| `kitten-tts-2-mini`, `kitten-tts-2-nano`, `kitten-tts-2-pico` | `f32`, `int8` (default), `int4` |
| `kitten-tts-mini-0.8`, `kitten-tts-micro-0.8`, `kitten-tts-nano-0.8` | `f32` (default), `int8` |

Add the precision after the model name to choose it. For KittenTTS 2 Mini, Nano and Pico, `int8` and `int4` make the download smaller; speed and memory are the same as with `f32`, and `int4` sounds further from `f32` than `int8` does.

```sh
multimodal run kitten-tts-nano-0.8:int8 'Hello from KittenTTS.' -o nano.wav
```

On Linux x86-64 CPUs the compact models use one thread for each physical core, from 2 to 4; other CPUs use 2. `--threads` overrides this. Which precision of a 0.8 model is faster depends on the CPU. With AVX-512 and VNNI on AMD (Zen 4 or later), `int8` is the faster one (mini: 0.30 s against 0.59 s for an 11-second sentence with 4 threads on a Ryzen 9 9900X). On Intel Xeon with AVX-512 VNNI it is faster with `--threads 1` (mini: 1.7 s against 2.4 s on Cascade Lake); more threads have not been measured there with this version. Without AVX-512 VNNI, as on AMD Zen 3 and earlier, the `int8` models take 1.6 to 1.9 times as long as `f32` (with 4 threads on a Ryzen 9 5900XT, a 14-second passage: nano 0.77 s against 0.48 s, mini 2.2 s against 1.2 s), so choose `int8` there for the smaller download (mini 119 MB against 296 MB). On Arm64 Linux and Apple silicon `int8` is about twice as fast as `f32` (Apple M6: nano 0.16 s against 0.30 s, mini 0.38 s against 0.80 s; Arm64 Linux, 8 vCPUs: mini 0.67 s against 1.30 s), with the same download saving. Armv8.0 CPUs, such as the Raspberry Pi 4, lack the dot-product instructions that make `int8` fast, so start with `f32` there.

On a Linux x86-64 CPU `kitten-tts-2-gguf:q8_0` uses one thread for each physical core, from 2 to 4 (1 where only one CPU can run them); other CPUs use 2. `kitten-tts-2-gguf:ternary` uses one for each physical core, up to 8. `--threads` overrides this. The [benchmarks](../benchmarks.md) use `multimodal serve --device cpu --threads 8` on a CPU. On an x86-64 CPU, `q8_0` gives the same audio at 1, 2, 3, 4 and 8 threads, as do the compact packs at 2 and 8 threads and `ternary` at one seed.

`kitten-tts-2-gguf` downloads 3.3 GB and peaked at about 8 GB of memory on an Apple silicon Mac (5.5 GB with `--device cpu`). `kitten-tts-2-gguf:ternary` downloads 2.0 GB and reserves about 6.5 GB of GPU memory on an NVIDIA card with 10 GB or more and about 13 GB on a 24 GB AMD card; on a GPU with less free memory it switches to a smaller profile that needs about 4.3 GB. On an NVIDIA GPU that it has to itself, it also speaks up to 4 requests at the same time. The extra memory for them (about 3.5 GB with 4 long texts) is taken only while requests overlap and the card has room, and is kept until the model is unloaded or another model needs the card. It is then given back once the requests already started are done. When the card has no room, another model is on it, or `--max-memory` is under about 12 GB, requests are served one after another. On an x86-64 CPU it peaks at about 3.3 GB and speaks about 1.4 times faster than real time on 4 AMD EPYC cores with AVX-512, where `q8_0` takes about 3 times as long as the speech lasts. On a Windows CPU, `ternary` is about 5 to 6 times faster than `q8_0` in about a third of the memory: on 4 Intel Xeon cores it makes 26 seconds of speech in 25 seconds and peaks at about 3 GB, where `q8_0` takes 140 seconds and about 8 GB. On Linux ARM64, peak memory for a 20-word sentence and for 1,000 characters of text was about 290 MB and 310 MB with `kitten-tts-nano-0.8`. With `kitten-tts-2-mini` on Linux x86-64 it was about 580 MB and 770 MB. Both fit on 8 GB machines.

Send up to 8,192 UTF-8 bytes per request to compact packs. [Build from source](../build.md#development-builds)
