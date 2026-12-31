# Moonshine Streaming speech-to-text

Moonshine Streaming transcribes English speech, from recordings or live audio. It comes in three sizes: `moonshine-streaming-tiny`, `moonshine-streaming-small` and `moonshine-streaming-medium`. Bigger is more accurate and slower.

## Run it

Save a recording as `speech.wav` or download this sample.

```sh
curl -fsSL https://raw.githubusercontent.com/ggml-org/whisper.cpp/d2c6f05a46dacf663e357bcf0ed40f542a72825d/samples/jfk.wav -o speech.wav
```

Pull the model, then start [`multimodal serve`](../server.md) in another terminal for the HTTP examples.

```sh
multimodal pull moonshine-streaming-tiny
multimodal serve
```

### Transcription

```sh
multimodal run moonshine-streaming-tiny speech.wav
```

```sh
curl -fsS http://127.0.0.1:8000/v1/audio/transcriptions \
  -F model=moonshine-streaming-tiny -F file=@speech.wav \
  -F response_format=text
```

### Batch transcription

Give up to 16 recordings at once. You get one transcript for each, in the order given. A recording can be up to four hours and 256 MiB (25 MiB when the server listens on a network address).

```sh
multimodal run moonshine-streaming-tiny --in audio=speech.wav --in audio=speech.wav
```

### Subtitles and silence

Write subtitles, with one time span for each part of the recording. `vad` skips long silences and noise.

```sh
multimodal run moonshine-streaming-tiny speech.wav --set vad=true -o speech.srt
```

```sh
curl -fsS http://127.0.0.1:8000/v1/audio/transcriptions \
  -F model=moonshine-streaming-tiny -F file=@speech.wav \
  -F vad=true -F response_format=srt
```

### Streaming

To see words as you speak, run `multimodal listen moonshine-streaming-tiny` or press the microphone on the [local page](../ui.md).

For a recording, `--stream` prints the transcript while it is decoded. Over HTTP, text arrives as `transcript.text.delta` events.

```sh
multimodal run moonshine-streaming-tiny speech.wav --stream
```

```sh
curl -fsSN http://127.0.0.1:8000/v1/audio/transcriptions \
  -F model=moonshine-streaming-tiny -F file=@speech.wav \
  -F stream=true
```

For live audio, use the [WebSocket route](../server.md#websocket-speech-and-live-transcription) `/v1/audio/transcriptions/stream`. Send this message first, then 16 kHz mono float32 audio, at most 30 minutes ahead of the model. Text arrives when the speaker pauses for half a second, or after 20 seconds without a pause.

```json
{"type":"session.config","session":{"model":"moonshine-streaming-tiny"}}
```

### Several requests at once

On Linux x86-64, `multimodal serve` transcribes up to 16 requests at the same time on a GPU and 8 on a CPU; further ones wait. Send them in parallel. Other CPUs do not batch. A GPU batch can change a word now and then.

On a CPU it uses one thread per physical core, up to 8; `--threads` changes that. A part that gives no text is retried in pieces, unless you set `max_tokens`.

### Settings

Set these with `--set name=value`. Over HTTP, `lanes` is a form field, and the others go in `control`, such as `control={"max_chunk_sec":10}`.

| Setting | What it does | Default |
|---|---|---|
| `max_chunk_sec` | Longest part that a recording is split into, 1 to 30 seconds. Very short parts can split a word | 30 |
| `max_tokens` | Most tokens to write for each part | 6.5 for each second |
| `lanes` | Workers for many recordings at once, 1 to 8. Use 8 only on a Linux server with more than 8 L3 caches (`lscpu` shows them), with `multimodal serve --set lanes=8`. About 0.7 GB more memory | 1 |

## Precisions and memory

Each size comes as `f32` (the default), `bf16`, `f16` and `q8_0`. Tiny takes about 0.3 GB of memory and Medium 1.3 GB on a CPU. On an iPhone, add `--device iphone`.

The weights are [MIT](https://huggingface.co/moonshine-ai/moonshine-streaming-tiny). [Licences](../licences.md) · [Build from source](../build.md)
