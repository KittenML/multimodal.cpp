# Nemotron 3.5 ASR speech-to-text

Nemotron 3.5 ASR transcribes speech in 40 languages and locales, from recordings or live audio.

## Run it

Save a recording as `speech.wav` or download this sample.

```sh
curl -fsSL https://raw.githubusercontent.com/ggml-org/whisper.cpp/d2c6f05a46dacf663e357bcf0ed40f542a72825d/samples/jfk.wav -o speech.wav
```

Pull the model, then start [`multimodal serve`](../server.md) in another terminal for the HTTP examples.

```sh
multimodal pull nemotron-3.5-asr-streaming
multimodal serve
```

### Transcription

```sh
multimodal run nemotron-3.5-asr-streaming speech.wav
```

```sh
curl -fsS http://127.0.0.1:8000/v1/audio/transcriptions \
  -F model=nemotron-3.5-asr-streaming -F file=@speech.wav \
  -F response_format=text
```

A recording can be up to four hours and 256 MiB (25 MiB when the server listens on a network address).

For your microphone, use `multimodal listen nemotron-3.5-asr-streaming`.

### Batch transcription

Give up to 16 recordings at once. You get one transcript for each, in the order given.

```sh
multimodal run nemotron-3.5-asr-streaming --in audio=speech.wav --in audio=speech.wav
```

### Languages

The language is detected. You can also set a locale, such as `en-US` or `de-DE`. The [model card](https://huggingface.co/nvidia/nemotron-3.5-asr-streaming-0.6b) lists them.

```sh
multimodal run nemotron-3.5-asr-streaming speech.wav --language en-US
```

```sh
curl -fsS http://127.0.0.1:8000/v1/audio/transcriptions \
  -F model=nemotron-3.5-asr-streaming -F file=@speech.wav \
  -F language=en-US -F response_format=text
```

### Word timestamps

Get the start and end of each word in seconds. For subtitles, use `-o speech.srt` or `response_format=srt`.

```sh
multimodal run nemotron-3.5-asr-streaming speech.wav --set timestamps=word -o words.verbose_json
```

```sh
curl -fsS http://127.0.0.1:8000/v1/audio/transcriptions \
  -F model=nemotron-3.5-asr-streaming -F file=@speech.wav \
  -F 'timestamp_granularities[]=word' -F response_format=verbose_json -o words.verbose_json
```

### Streaming

Print the transcript while it is decoded. Over HTTP, text arrives as `transcript.text.delta` events.

```sh
multimodal run nemotron-3.5-asr-streaming speech.wav --stream
```

```sh
curl -fsSN http://127.0.0.1:8000/v1/audio/transcriptions \
  -F model=nemotron-3.5-asr-streaming -F file=@speech.wav \
  -F stream=true
```

For live audio, use the [WebSocket route](../server.md#websocket-speech-and-live-transcription) `/v1/audio/transcriptions/stream`. Send this message first, then 16 kHz mono float32 audio, at most 30 minutes ahead of the model, or 10 with `vad`. A session can be up to four hours long.

```json
{"type":"session.config","session":{"model":"nemotron-3.5-asr-streaming","control":{"num_lookahead_tokens":3}}}
```

### Settings

Set these with `--set name=value`, or in `control` over HTTP.

```sh
curl -fsS http://127.0.0.1:8000/v1/audio/transcriptions \
  -F model=nemotron-3.5-asr-streaming -F file=@speech.wav \
  -F 'control={"num_lookahead_tokens":13}' -F response_format=text
```

| Setting | What it does | Default |
|---|---|---|
| `num_lookahead_tokens` | How much audio is read at a time: `0`, `1`, `3`, `6` or `13` for 80, 160, 320, 560 or 1120 ms. Less is faster on live audio, and less accurate | `3` |
| `strip_lang_tags` | `false` keeps the tag of the detected language, such as `<en-US>`, in the text | `true` |

`vad` skips silence, and `diarizer` [puts speakers on the transcript](../cli.md#who-said-what). Over HTTP, both are form fields.

### Several requests at once

With `f32` on an NVIDIA or AMD GPU, `multimodal serve` transcribes up to 32 uploads and live sessions at the same time. `q8_0` does so on NVIDIA GPUs, and `f16` and `bf16` on the RTX 40 and RX 7900 series. Further ones wait, and a live session holds its place until it ends. Other setups, CPUs and Macs included, do not batch.

A long recording can differ in a few words when others run beside it. Waiting audio takes about 230 MB of main memory for each hour. On NVIDIA GPUs, `f32` can move a word time or change a close word; `NVIDIA_TF32_OVERRIDE=0` reduces this.

## Precisions and memory

Choose a precision with a suffix, such as `nemotron-3.5-asr-streaming:q8_0`. On an iPhone, add `--device iphone`.

| Precision | Download | Memory on a CPU |
|---|---|---|
| `f32` (default) | 2.6 GB | 2.6 GB. A GPU takes 3.1 GB, and 5.3 GB for many at once |
| `f16`, `bf16` | 1.3 GB | 1.4 GB |
| `q8_0` | 0.8 GB | 0.9 GB |

The weights are [OpenMDW-1.1](https://huggingface.co/nvidia/nemotron-3.5-asr-streaming-0.6b). [Licences](../licences.md) · [Build from source](../build.md)
