# Kokoro text-to-speech

## Run it

Pull the model, then start [`multimodal serve`](../server.md) in another terminal for the HTTP examples.

```sh
multimodal pull kokoro
multimodal serve
```

### Preset voices

Select a voice with `--voice`. To repeat a take on the same device, set an optional seed from 0 to 4294967295.

```sh
multimodal run kokoro Hello --voice af_heart --seed 42 -o hello.wav
```

```sh
curl -fsS http://127.0.0.1:8000/v1/audio/speech \
  -H 'Content-Type: application/json' \
  -d '{"model":"kokoro","input":"Hello","voice":"af_heart","seed":42,"response_format":"wav"}' \
  -o hello.wav
```

OpenAI's voice names also work on their own: `alloy`, `echo`, `fable`, `onyx` and `nova` select the Kokoro voice with the same name, and `shimmer` selects `af_bella`. On `/v1/audio/speech`, OpenAI's other voice names, such as `ash` and `coral`, get the default `af_heart`. Kokoro also answers to the model name `tts-1`, so OpenAI clients need only a new base URL.

### Local weights

For a local Kokoro-82M GGUF, use its precision tag and keep the matching `my-voice.gguf.sha256` alongside it. The CLI starts a private runner for this command.

```sh
multimodal run kokoro:f32 Hello --set weights=./my-voice.gguf -o hello.wav
```

To convert a compatible fine-tune, put `config.json` and `voices/*.pt` (including `af_heart.pt`) beside the checkpoint. From this repository, use [audio.cpp at the pinned commit](https://github.com/0xShug0/audio.cpp/tree/b913f2e4cfc731eb97712af5545d80f3dbd68cad) and Python 3.11 with PyTorch 2.8, NumPy 1.26.4 and gguf 0.19.0. The converter writes both files.

```sh
python3 models/kokoro/tools/kokoro_gguf.py --sdk ../audio.cpp --local ./model/voice.pth --out my-voice.gguf
```

### Voice blending

Join voice names with `+` to blend them.

```sh
multimodal run kokoro Hello --voice 'af_heart+af_bella' -o blend.wav
```

```sh
curl -fsS http://127.0.0.1:8000/v1/audio/speech \
  -H 'Content-Type: application/json' \
  -d '{"model":"kokoro","input":"Hello","voice":"af_heart+af_bella","response_format":"wav"}' \
  -o blend.wav
```

### Pronunciation

In English, prices and times are read the way they are said: `$5.99` is "5 dollars and 99 cents" and `3:05` is "3 oh 5".

Say how a word sounds with `[word](/sounds/)`. The sounds can be in the notation of dictionaries and Wikipedia (IPA) or in [Kokoro's own](https://github.com/hexgrad/misaki/blob/main/EN_PHONES.md). This works in every language, on the page and over HTTP too.

```sh
multimodal run kokoro 'I met [Siobhan](/ʃɪˈvɔːn/) in [Worcester](/ˈwʊstər/).' -o names.wav
```

A sound that Kokoro does not know gets an error that names it. A Markdown link such as `[Docs](/docs/)` looks the same and is spoken as sounds, so take such links out of the text.

### Speed

Set a speed from 0.5 to 2. Use 0.9 to slow the voice slightly.

```sh
multimodal run kokoro 'A little slower.' --set speed=0.9 -o speech.wav
```

```sh
curl -fsS http://127.0.0.1:8000/v1/audio/speech \
  -H 'Content-Type: application/json' \
  -d '{"model":"kokoro","input":"A little slower.","speed":0.9,"response_format":"wav"}' \
  -o speech.wav
```

### Streaming

Stream raw 24 kHz PCM as Kokoro generates it. On an x86-64 CPU or a Mac CPU, the sound starts when the first sentence is ready, or the first few if a long one follows. Streaming pauses can differ from buffered output. ARM64 Linux and Android CPUs use the same phoneme chunks for streaming and buffered output.

```sh
multimodal run kokoro 'Hello there. How are you today?' --stream -o speech.pcm
```

```sh
curl -fsSN http://127.0.0.1:8000/v1/audio/speech \
  -H 'Content-Type: application/json' \
  -d '{"model":"kokoro","input":"Hello there. How are you today?","stream":true,"response_format":"pcm"}' \
  -o speech.pcm
```

Kokoro returns only sound. It does not say when each word is spoken.

### Several requests at once

On NVIDIA and AMD GPUs, `multimodal serve` speaks up to 16 requests at the same time and lets further ones wait. Send them in parallel; there is nothing to set. Each answer is the same as when it is spoken alone.

### Languages

Choose a voice for the language you want. Spanish works on Linux CPU with the `ef_dora` voice.

```sh
multimodal run kokoro 'Buenos días.' --language es --voice ef_dora -o spanish.wav
```

```sh
curl -fsS http://127.0.0.1:8000/v1/audio/speech \
  -H 'Content-Type: application/json' \
  -d '{"model":"kokoro","input":"Buenos días.","language":"es","voice":"ef_dora","response_format":"wav"}' \
  -o spanish.wav
```

## Precisions and memory

`f32` is the default. CPU, CUDA, ROCm and iPhone (with Metal) also offer `bf16`, `f16`, `q4_k` and `f32-multilingual`. On CPU the default uses up to about 1 GB of host memory on Linux and 1.8 GB on a Mac for one request at a time (about 2 GB on a Mac for long texts at speed 0.5). It uses device memory on CUDA and ROCm as requests need it (we measured up to 3.5 GB on CUDA, and 5.5 GB for long texts at speed 0.5; up to 2.1 GB on ROCm, those texts included; these are measurements, not limits), or 0.95 GB of process memory on Metal. On an iPhone 17 Pro, `f32-multilingual` reached the default memory limit of one app (3,376 MiB): it ran, with no headroom under that limit. The test app did not have Apple's increased memory limit, which the CLI's signing asks for.

In v0.1.5, a single `f32` CPU request reached 4.6 GiB of process footprint on an Apple M6. [Memory measurements](https://github.com/KittenML/multimodal.cpp/issues/608)

On a Mac with SME2 (M4 and later) the CPU path runs large convolutions on the chip's matrix unit. `KITTEN_ACCEL_SGEMM=0` turns that off; on an M6 it is slower without it (about 580 to 600 ms against 356 ms median).

For Japanese, use the multilingual pack (`f32-multilingual`) with MeCab (`sudo apt install libmecab2` on Ubuntu or Debian). On an iPhone only English was checked: Japanese needs MeCab, which the runner app does not include. See the [Android](../hardware/android.md) and [iPhone](../hardware/iphone.md) guides and [build from source](../build.md#model-builds).
