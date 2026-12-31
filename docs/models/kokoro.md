# Kokoro text-to-speech

## Run it

Pull the model, then start [`multimodal serve`](../server.md) in another terminal for the HTTP examples.

```sh
multimodal pull kokoro
multimodal serve
```

### Preset voices

Select a voice with `--voice`; `multimodal show kokoro` lists them. Set a seed (0 to 4294967295) to repeat a take on the same device.

```sh
multimodal run kokoro Hello --voice af_heart --seed 42 -o hello.wav
```

```sh
curl -fsS http://127.0.0.1:8000/v1/audio/speech \
  -H 'Content-Type: application/json' \
  -d '{"model":"kokoro","input":"Hello","voice":"af_heart","seed":42,"response_format":"wav"}' \
  -o hello.wav
```

OpenAI clients can keep the model name `tts-1` and the voices `alloy`, `echo`, `fable`, `onyx`, `nova` and `shimmer` (`af_bella`). Over HTTP, OpenAI's other voice names get `af_heart`.

### Voice blending

Join voice names with `+` to blend them. The first one sets the language. On the [local page](../ui.md), open **Voice**, turn on **Blend voices** and pick two or more.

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

Write `[word](/sounds/)` to say how a word sounds, in IPA or in [Kokoro's own notation](https://github.com/hexgrad/misaki/blob/main/EN_PHONES.md). Take Markdown links out of a text: they look the same. An unknown sound gives an error that names it. In English, `$5.99` and `3:05` are read as prices and times.

```sh
multimodal run kokoro 'I met [Siobhan](/ʃɪˈvɔːn/) in [Worcester](/ˈwʊstər/).' -o names.wav
```

```sh
curl -fsS http://127.0.0.1:8000/v1/audio/speech \
  -H 'Content-Type: application/json' \
  -d '{"model":"kokoro","input":"I met [Siobhan](/ʃɪˈvɔːn/).","response_format":"wav"}' \
  -o names.wav
```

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

Stream raw 24 kHz PCM as Kokoro generates it. On a CPU, the sound starts after the first sentence or so, and pauses can differ from unstreamed speech. Kokoro does not give word timings.

```sh
multimodal run kokoro 'Hello there. How are you today?' --stream -o speech.pcm
```

```sh
curl -fsSN http://127.0.0.1:8000/v1/audio/speech \
  -H 'Content-Type: application/json' \
  -d '{"model":"kokoro","input":"Hello there. How are you today?","stream":true,"response_format":"pcm"}' \
  -o speech.pcm
```

### Several requests at once

On NVIDIA and AMD GPUs, `multimodal serve` speaks up to 16 requests at the same time; further ones wait. Send them in parallel.

### Languages

Choose a voice for the language you want. Spanish works on Linux CPU with the `ef_dora` voice.

For Japanese, use `kokoro:f32-multilingual` with MeCab (`sudo apt install libmecab2` on Ubuntu or Debian). On an iPhone, only English is checked, and Japanese does not work.

```sh
multimodal run kokoro 'Buenos días.' --language es --voice ef_dora -o spanish.wav
```

```sh
curl -fsS http://127.0.0.1:8000/v1/audio/speech \
  -H 'Content-Type: application/json' \
  -d '{"model":"kokoro","input":"Buenos días.","language":"es","voice":"ef_dora","response_format":"wav"}' \
  -o spanish.wav
```

### Local weights

Run your own Kokoro-82M GGUF, with its `my-voice.gguf.sha256` beside it.

```sh
multimodal run kokoro:f32 Hello --set weights=./my-voice.gguf -o hello.wav
```

To convert a fine-tune, put `config.json` and `voices/*.pt`, with `af_heart.pt`, beside the checkpoint. Run this in a checkout of this repository, next to [audio.cpp at this commit](https://github.com/0xShug0/audio.cpp/tree/b913f2e4cfc731eb97712af5545d80f3dbd68cad).

```sh
# Python 3.11 with PyTorch 2.8, NumPy 1.26.4 and gguf 0.19.0
python3 models/kokoro/tools/kokoro_gguf.py --sdk ../audio.cpp --local ./model/voice.pth --out my-voice.gguf
```

## Precisions and memory

`f32` is the default. CPU, CUDA, ROCm and iPhone also offer `bf16`, `f16`, `q4_k` and `f32-multilingual`.

| Device | Memory of the default |
|---|---|
| CPU | 1 GB on Linux, 1.8 GB on a Mac |
| CUDA | 3.5 GB, or 5.5 GB for long texts at speed 0.5 |
| ROCm | 2.1 GB |
| Metal | 0.95 GB |

Long texts at speed 0.5 take about 2 GB on a Mac's CPU. On an iPhone, `f32-multilingual` reaches the memory limit of an app without Apple's increased limit.

See the [Android](../hardware/android.md) and [iPhone](../hardware/iphone.md) guides and [build from source](../build.md#model-builds).
