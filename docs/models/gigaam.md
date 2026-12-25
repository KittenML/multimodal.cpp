# GigaAM

GigaAM transcribes recordings of any length up to four hours: v3 in Russian, v4 in Russian and English, Multilingual v2 in 21 languages. v4 and Multilingual v2 also transcribe live audio.

| Model | Languages | Writes | Decoder |
|---|---|---|---|
| `gigaam-v4-rnnt` | Russian, English | Sentences, or words as spoken | Transducer |
| `gigaam-v4-ctc` | Russian, English | Sentences, or words as spoken | CTC, a little faster |
| `gigaam-multilingual-v2-rnnt` | [21 languages](#languages) | Sentences, or words as spoken | Transducer |
| `gigaam-v3-e2e-rnnt` | Russian | Sentences | Transducer |
| `gigaam-v3-e2e-ctc` | Russian | Sentences | CTC, a little faster |
| `gigaam-v3-rnnt` | Russian | Words as spoken | Transducer |
| `gigaam-v3-ctc` | Russian | Words as spoken | CTC, a little faster |

Sentences have punctuation, capitals and numbers. Words as spoken are lowercase and nothing else. `gigaam-v4`, `gigaam-multilingual-v2` and `gigaam-v3` are short for `gigaam-v4-rnnt`, `gigaam-multilingual-v2-rnnt` and `gigaam-v3-e2e-rnnt`.

## Run it

Save a recording as `speech.wav` or download this sample.

```sh
curl -fsSL https://cdn.chatwm.opensmodel.sberdevices.ru/GigaAM/example.wav -o speech.wav
```

Pull the model, then start [`multimodal serve`](../server.md) in another terminal for the HTTP examples.

```sh
multimodal pull gigaam-v4-rnnt
multimodal serve
```

### Transcription

An upload can be up to four hours long and [256 MiB](../server.md#post-v1audiotranscriptions) large, or 25 MiB when the server listens on a network address.

```sh
multimodal run gigaam-v4-rnnt speech.wav
```

```sh
curl -fsS http://127.0.0.1:8000/v1/audio/transcriptions \
  -F model=gigaam-v4-rnnt -F file=@speech.wav \
  -F response_format=text
```

### Word and segment times

```sh
multimodal run gigaam-v4-rnnt speech.wav --set timestamps=word -o speech.srt
```

```sh
curl -fsS http://127.0.0.1:8000/v1/audio/transcriptions \
  -F model=gigaam-v4-rnnt -F file=@speech.wav \
  -F response_format=verbose_json -F 'timestamp_granularities[]=word'
```

### Batch transcription

Give GigaAM up to 16 recordings at once. It returns one transcript per recording, in the order given.

```sh
multimodal run gigaam-v4-rnnt --in audio=speech.wav --in audio=speech.wav
```

### Streaming

With a recording of over 30 seconds, print each part of the transcript as soon as it is written. Over HTTP, text arrives as `transcript.text.delta` events, then the whole transcript in `transcript.text.done`.

```sh
multimodal run gigaam-v4-rnnt speech.wav --stream
```

```sh
curl -fsSN http://127.0.0.1:8000/v1/audio/transcriptions \
  -F model=gigaam-v4-rnnt -F file=@speech.wav \
  -F stream=true
```

For live audio, use the [WebSocket route](../server.md#websocket-speech-and-live-transcription) `/v1/audio/transcriptions/stream` with v4 or Multilingual v2. Send this message first, then 16 kHz mono float32 audio as it is recorded.

```json
{"type":"session.config","session":{"model":"gigaam-v4-rnnt"}}
```

### Sentences or words as spoken

v4 and Multilingual v2 write sentences unless `head` is `raw`.

```sh
multimodal run gigaam-v4-rnnt speech.wav --set head=raw
```

```sh
curl -fsS http://127.0.0.1:8000/v1/audio/transcriptions \
  -F model=gigaam-v4-rnnt -F file=@speech.wav \
  -F 'control={"head":"raw"}' -F response_format=text
```

### Latency

On live audio v4 and Multilingual v2 read 640 ms at a time. Set `future_context_ms` to `160` or `320` to get text sooner; it makes more mistakes the less it hears ahead. A recording is heard as a whole unless you set it.

```json
{"type":"session.config","session":{"model":"gigaam-v4-rnnt","control":{"future_context_ms":160}}}
```

```sh
multimodal run gigaam-v4-rnnt speech.wav --set future_context_ms=640
```

### Languages

Multilingual v2 finds the language itself. You can also name it, or several with hyphens as in `ru-kk`. The languages are Armenian `hy`, Azerbaijani `az`, Bashkir `ba`, Belarusian `be`, Dutch `nl`, English `en`, French `fr`, Georgian `ka`, German `de`, Italian `it`, Kazakh `kk`, Kyrgyz `ky`, Polish `pl`, Portuguese `pt`, Romanian `ro`, Russian `ru`, Spanish `es`, Tajik `tg`, Tatar `tt`, Turkmen `tk` and Uzbek `uz`.

```sh
multimodal run gigaam-multilingual-v2-rnnt speech.wav --language ru
```

```sh
curl -fsS http://127.0.0.1:8000/v1/audio/transcriptions \
  -F model=gigaam-multilingual-v2-rnnt -F file=@speech.wav \
  -F language=ru -F response_format=text
```

### Several requests at once

`multimodal serve` transcribes requests that arrive together in one batch on a GPU. Send them in parallel; there is nothing to set.

On a CPU the model computes on one thread per physical core (on Windows, per logical one), up to 8, unless `--threads` says otherwise.

## Long recordings

GigaAM takes 30 seconds at once. In a longer recording its own speech detector finds where people speak, and the parts between pauses are transcribed one by one. These settings change where it cuts:

| Setting | What it does | Default |
|---|---|---|
| `strict_limit_duration` | The longest part, in seconds, from 12 to 30 | 30 |
| `merge_gap` | Speech closer together than this many seconds stays in one part | 0.7 |
| `pad` | Seconds added before and after a part | 0.2 |
| `threshold`, `neg_threshold` | Probability that starts speech, and below which it ends | 0.5, 0.35 |
| `min_speech_duration` | Speech shorter than this many seconds is dropped | 0.1 |
| `min_silence_duration` | Silence shorter than this many seconds does not end speech | 0.1 |

```sh
multimodal run gigaam-v4-rnnt speech.wav --set strict_limit_duration=20
```

```sh
curl -fsS http://127.0.0.1:8000/v1/audio/transcriptions \
  -F model=gigaam-v4-rnnt -F file=@speech.wav \
  -F 'control={"strict_limit_duration":20}'
```

## Precisions and memory

Each model comes as `f32` (the default), `bf16`, `f16` and `q8_0`. On Linux x86-64 v3 and v4 run on a CPU, an NVIDIA card (CUDA) or an AMD card (ROCm), Multilingual v2 on a CPU or an AMD card. On Windows v3 runs on a CPU or an NVIDIA card. `gigaam-v3-e2e-rnnt` also runs on a Mac, on the GPU or the CPU, and on the CPU of an Android phone. The weights are MIT: [v4](https://huggingface.co/ai-sage/GigaAM-v4), [Multilingual v2](https://huggingface.co/ai-sage/GigaAM-Multilingual-v2), [v3](https://huggingface.co/ai-sage/GigaAM-v3). [Licences](../licences.md)

[Build from source](../build.md)
