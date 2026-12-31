# Kokoro text-to-speech

Kokoro turns text into speech with preset voices.

## Models

| Model | Precisions | Pack for Japanese |
| --- | --- | --- |
| `kokoro` | `f32` (default), `bf16`, `f16`, `q4_k` | `f32-multilingual` |

Kokoro also answers to the model name `tts-1`, so OpenAI clients need only a new base URL.

## Run it

Pull the model, then start [`multimodal serve`](../server.md) in another terminal for the HTTP examples.

```sh
multimodal pull kokoro
multimodal serve
```

### Preset voices

Select a voice with `--voice`. To repeat a take on the same device, set an optional seed from 0 to 4294967295.

CLI:

```sh
multimodal run kokoro Hello --voice af_heart --seed 42 -o hello.wav
```

HTTP:

```sh
curl -fsS http://127.0.0.1:8000/v1/audio/speech \
  -H 'Content-Type: application/json' \
  -d '{"model":"kokoro","input":"Hello","voice":"af_heart","seed":42,"response_format":"wav"}' \
  -o hello.wav
```

OpenAI's voice names also work on their own:

| Name | Voice |
| --- | --- |
| `alloy`, `echo`, `fable`, `onyx`, `nova` | The Kokoro voice with the same name |
| `shimmer` | `af_bella` |
| Others, such as `ash` and `coral`, on `/v1/audio/speech` | The default `af_heart` |

### Local weights

For a local Kokoro-82M GGUF, use its precision tag and keep the matching `my-voice.gguf.sha256` alongside it. The CLI starts a private runner for this command.

```sh
multimodal run kokoro:f32 Hello --set weights=./my-voice.gguf -o hello.wav
```

To convert a compatible fine-tune:

1. Put `config.json` and `voices/*.pt` (including `af_heart.pt`) beside the checkpoint.
2. From this repository, use [audio.cpp at the pinned commit](https://github.com/0xShug0/audio.cpp/tree/b913f2e4cfc731eb97712af5545d80f3dbd68cad) and Python 3.11 with PyTorch 2.8, NumPy 1.26.4 and gguf 0.19.0.

The converter writes both files.

```sh
python3 models/kokoro/tools/kokoro_gguf.py --sdk ../audio.cpp --local ./model/voice.pth --out my-voice.gguf
```

### Voice blending

Join voice names with `+` to blend them. The first one sets the language. On the [local page](../ui.md), open **Voice**, turn on **Blend voices** and pick two or more.

CLI:

```sh
multimodal run kokoro Hello --voice 'af_heart+af_bella' -o blend.wav
```

HTTP:

```sh
curl -fsS http://127.0.0.1:8000/v1/audio/speech \
  -H 'Content-Type: application/json' \
  -d '{"model":"kokoro","input":"Hello","voice":"af_heart+af_bella","response_format":"wav"}' \
  -o blend.wav
```

### Pronunciation

In English, prices and times are read the way they are said: `$5.99` is "5 dollars and 99 cents" and `3:05` is "3 oh 5".

Say how a word sounds with `[word](/sounds/)`.

- The sounds can be in the notation of dictionaries and Wikipedia (IPA) or in [Kokoro's own](https://github.com/hexgrad/misaki/blob/main/EN_PHONES.md).
- This works in every language, on the page and over HTTP too.

```sh
multimodal run kokoro 'I met [Siobhan](/ʃɪˈvɔːn/) in [Worcester](/ˈwʊstər/).' -o names.wav
```

- A sound that Kokoro does not know gets an error that names it.
- A Markdown link such as `[Docs](/docs/)` looks the same and is spoken as sounds, so take such links out of the text.

### Speed

Set a speed from 0.5 to 2. Use 0.9 to slow the voice slightly.

CLI:

```sh
multimodal run kokoro 'A little slower.' --set speed=0.9 -o speech.wav
```

HTTP:

```sh
curl -fsS http://127.0.0.1:8000/v1/audio/speech \
  -H 'Content-Type: application/json' \
  -d '{"model":"kokoro","input":"A little slower.","speed":0.9,"response_format":"wav"}' \
  -o speech.wav
```

### Streaming

Stream raw 24 kHz PCM as Kokoro generates it.

CLI:

```sh
multimodal run kokoro 'Hello there. How are you today?' --stream -o speech.pcm
```

HTTP:

```sh
curl -fsSN http://127.0.0.1:8000/v1/audio/speech \
  -H 'Content-Type: application/json' \
  -d '{"model":"kokoro","input":"Hello there. How are you today?","stream":true,"response_format":"pcm"}' \
  -o speech.pcm
```

- On an x86-64 CPU or a Mac CPU, the sound starts when the first sentence is ready, or the first few if a long one follows.
- Streaming pauses can differ from buffered output.
- ARM64 Linux and Android CPUs use the same phoneme chunks for streaming and buffered output.

Kokoro returns only sound. It does not say when each word is spoken.

### Several requests at once

On NVIDIA and AMD GPUs, `multimodal serve` speaks up to 16 requests at the same time and lets further ones wait. Send them in parallel; there is nothing to set. Each answer is the same as when it is spoken alone.

### Languages

Choose a voice for the language you want. Spanish works on Linux CPU with the `ef_dora` voice.

CLI:

```sh
multimodal run kokoro 'Buenos días.' --language es --voice ef_dora -o spanish.wav
```

HTTP:

```sh
curl -fsS http://127.0.0.1:8000/v1/audio/speech \
  -H 'Content-Type: application/json' \
  -d '{"model":"kokoro","input":"Buenos días.","language":"es","voice":"ef_dora","response_format":"wav"}' \
  -o spanish.wav
```

For Japanese, use the multilingual pack (`f32-multilingual`) with MeCab (`sudo apt install libmecab2` on Ubuntu or Debian). On an iPhone only English was checked: Japanese needs MeCab, which the runner app does not include.

## Precisions and memory

`f32` is the default. CPU, CUDA, ROCm and iPhone (with Metal) also offer `bf16`, `f16`, `q4_k` and `f32-multilingual`.

Memory of the default, one request at a time:

| Device | Memory | Long texts at speed 0.5 |
| --- | --- | --- |
| CPU, Linux | Up to about 1 GB of host memory | |
| CPU, Mac | Up to about 1.8 GB of host memory | About 2 GB |
| CUDA | Up to 3.5 GB of device memory | 5.5 GB |
| ROCm | Up to 2.1 GB of device memory | Included in the 2.1 GB |
| Metal | 0.95 GB of process memory | |

On CUDA and ROCm, device memory is used as requests need it. The GPU figures are measurements, not limits.

## Kokoro notes

- On an iPhone 17 Pro, `f32-multilingual` reached the default memory limit of one app (3,376 MiB). It ran, with no headroom under that limit. The test app did not have Apple's increased memory limit, which the CLI's signing asks for.
- On a Mac with SME2 (M4 and later) the CPU path runs large convolutions on the chip's matrix unit. `KITTEN_ACCEL_SGEMM=0` turns that off. On an M6 it is slower without it (about 580 to 600 ms against 356 ms median).

See the [Android](../hardware/android.md) and [iPhone](../hardware/iphone.md) guides and [build from source](../build.md#model-builds).
