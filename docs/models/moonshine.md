# Moonshine Streaming

Moonshine Streaming transcribes English speech, from recordings or from live audio. It comes in three sizes: `moonshine-streaming-tiny`, `moonshine-streaming-small` and `moonshine-streaming-medium`. Bigger is more accurate and slower.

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

A recording can be up to 4 hours long and 256 MiB large, or 25 MiB when the server listens on a network address. Recordings over 30 seconds are split into parts. `max_chunk_sec`, from 1 to 30, makes the parts shorter; each is cut at its quietest point, and very short parts can split a word. `max_tokens` caps the words of each part, in tokens of the model; without it a part gets up to 6.5 tokens for each second of audio, as the publisher sets it. On the command line use `--set`; over HTTP, `control={"max_chunk_sec":10}`.

```sh
multimodal run moonshine-streaming-tiny speech.wav
```

```sh
curl -fsS http://127.0.0.1:8000/v1/audio/transcriptions \
  -F model=moonshine-streaming-tiny -F file=@speech.wav \
  -F response_format=text
```

### Batch transcription

Give Moonshine up to 16 recordings at once. It returns one transcript per recording, in the order given.

```sh
multimodal run moonshine-streaming-tiny --in audio=speech.wav --in audio=speech.wav
```

### Subtitles and silence

Write subtitles with one time span for each part of the recording. `vad` gives the model only the speech, which helps with long silences and noise.

```sh
multimodal run moonshine-streaming-tiny speech.wav -o speech.srt
```

```sh
curl -fsS http://127.0.0.1:8000/v1/audio/transcriptions \
  -F model=moonshine-streaming-tiny -F file=@speech.wav \
  -F vad=true -F response_format=srt
```

### Several requests at once

`multimodal serve` transcribes up to 16 requests at the same time on a GPU and 4 on an x86-64 CPU, and lets further ones wait; other CPUs take one at a time. Send them in parallel; there is nothing to set. On a GPU, requests transcribed together are rounded a little differently, so now and then a word differs from what the same recording gets on its own. While several are open it takes more memory than one request after another.

On a CPU the model computes on one thread per physical core, up to 8, unless `--threads` says otherwise. The [benchmarks](../benchmarks.md) use `multimodal serve --threads 8`.

### Streaming

Print the transcript while it is decoded. Over HTTP, text arrives as `transcript.text.delta` events, then the whole transcript in `transcript.text.done`.

```sh
multimodal run moonshine-streaming-tiny speech.wav --stream
```

```sh
curl -fsSN http://127.0.0.1:8000/v1/audio/transcriptions \
  -F model=moonshine-streaming-tiny -F file=@speech.wav \
  -F stream=true
```

For live audio, use the [WebSocket route](../server.md#websocket-speech-and-live-transcription) `/v1/audio/transcriptions/stream`. Send this message first, then 16 kHz mono float32 audio as it is recorded.

```json
{"type":"session.config","session":{"model":"moonshine-streaming-tiny"}}
```

Text arrives each time the speaker pauses for over half a second, or after 20 seconds without a pause.

## Precisions and memory

Each size comes as `f32` (the default), `bf16`, `f16` and `q8_0`. It runs on Linux x86-64, on a CPU, an NVIDIA card (CUDA) or an AMD card (ROCm), on Linux ARM64 CPUs, on the CPU of Android phones, and on Apple silicon Macs, on the CPU or with Metal. The weights are [MIT](https://huggingface.co/moonshine-ai/moonshine-streaming-tiny). [Licences](../licences.md)

[Build from source](../build.md)
