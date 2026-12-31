# TinyASR speech-to-text

TinyASR transcribes English, Russian and Ukrainian, from recordings or from live audio.

## Models

| Model | Precisions |
| --- | --- |
| `tinyasr` | `int4` (default), `f32`, `f16`, `bf16`, `q8_0`, `q4_k` |

The `int4` download is 46 MiB. The weights are [Apache-2.0](https://huggingface.co/TelegramMessenger/TinyASR/tree/0b8ad96c026b90e3d47e20fa2b3d7b0c87a68239). [Licences](../licences.md)

## Run it

Save a recording as `speech.wav` or download this sample.

```sh
curl -fsSL https://raw.githubusercontent.com/ggml-org/whisper.cpp/d2c6f05a46dacf663e357bcf0ed40f542a72825d/samples/jfk.wav -o speech.wav
```

Pull the model, then start [`multimodal serve`](../server.md) in another terminal for the HTTP examples.

```sh
multimodal pull tinyasr
multimodal serve
```

### Transcription

CLI:

```sh
multimodal run tinyasr speech.wav
```

HTTP:

```sh
curl -fsS http://127.0.0.1:8000/v1/audio/transcriptions \
  -F model=tinyasr -F file=@speech.wav -F language=en -F response_format=text
```

### Languages

The language is `en` (default), `ru` or `uk`. An HTTP request has to name it, as in the requests on this page.

```sh
multimodal run tinyasr speech.wav --language en
```

### Batch transcription

Give TinyASR up to 16 recordings at once. It returns one transcript per recording, in the order given.

```sh
multimodal run tinyasr --in audio=speech.wav --in audio=speech.wav
```

### Word timestamps

CLI:

```sh
multimodal run tinyasr speech.wav --set timestamps=word -o words.verbose_json
```

HTTP:

```sh
curl -fsS http://127.0.0.1:8000/v1/audio/transcriptions \
  -F model=tinyasr -F file=@speech.wav -F language=en \
  -F 'timestamp_granularities[]=word' -F response_format=verbose_json -o words.verbose_json
```

### Streaming

CLI:

```sh
multimodal run tinyasr speech.wav --stream
```

HTTP:

```sh
curl -fsSN http://127.0.0.1:8000/v1/audio/transcriptions \
  -F model=tinyasr -F file=@speech.wav -F language=en -F stream=true
```

For live audio, use the [WebSocket route](../server.md#websocket-speech-and-live-transcription)
`/v1/audio/transcriptions/stream`. Send this message first, then 16 kHz mono float32 audio as it is recorded. Text
arrives as `transcript.text.snapshot` events while you speak; a finished sentence is decoded a second time, and its
text can change then.

```json
{"type":"session.config","session":{"model":"tinyasr","language":"en"}}
```

On a slow computer, `"control":{"low_cpu":true}` in that message saves work during live audio.

### Beam size

The second pass searches four alternatives by default. `beam_size` takes 1 to 16.

```sh
multimodal run tinyasr speech.wav --set beam_size=1
```

## Precisions and memory

`int4`, the default, is the publisher's quantized weights. The other precisions come from the publisher's float32 weights.

```sh
multimodal run tinyasr:q8_0 speech.wav
```

| Tag | Download | Server memory, CPU | GPU memory, NVIDIA | Word errors, 30 LibriSpeech sentences on CPU |
| --- | --- | --- | --- | --- |
| `int4` | 46 MiB | 170 MiB | 630 MiB | 5.1% |
| `f32` | 243 MiB | 500 MiB | 800 MiB | 5.5% |
| `f16` | 124 MiB | 270 MiB | 720 MiB | 5.5% |
| `bf16` | 124 MiB | 280 MiB | 710 MiB | 5.5% |
| `q8_0` | 69 MiB | 230 MiB | 670 MiB | 5.6% |
| `q4_k` | 52 MiB | 210 MiB | 660 MiB | 5.6% |

- Memory is for one request at a time; it grows with the number of requests served at once.
- The publisher's own runtime made 5.1% word errors on the same sentences with its INT4 pack.
- On a CPU each request uses one thread unless the server's `threads` option says otherwise.
- On NVIDIA GPUs `f32` matrix maths uses the card's TF32 mode.

| Platform | Runs on |
| --- | --- |
| Linux x86-64 | CPU, an NVIDIA card (CUDA) or an AMD card (ROCm) |
| Linux ARM64 | CPU |
| Windows | CPU or CUDA |
| Apple silicon Macs | CPU or Metal |
| Android phones | CPU |
| iPhone | CPU or Metal |

## TinyASR notes

Paragraph breaks, language identification and context biasing of the publisher's library are not available.

[Speed and memory](../benchmarks/tinyasr.md)

[Build from source](../build.md)
