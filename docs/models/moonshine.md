# Moonshine Streaming speech-to-text

Moonshine Streaming transcribes English speech, from recordings or from live audio.

## Models

| Model | Precisions |
| --- | --- |
| `moonshine-streaming-tiny` | `f32` (default), `bf16`, `f16`, `q8_0` |
| `moonshine-streaming-small` | `f32` (default), `bf16`, `f16`, `q8_0` |
| `moonshine-streaming-medium` | `f32` (default), `bf16`, `f16`, `q8_0` |

Bigger is more accurate and slower. The weights are [MIT](https://huggingface.co/moonshine-ai/moonshine-streaming-tiny). [Licences](../licences.md)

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

CLI:

```sh
multimodal run moonshine-streaming-tiny speech.wav
```

HTTP:

```sh
curl -fsS http://127.0.0.1:8000/v1/audio/transcriptions \
  -F model=moonshine-streaming-tiny -F file=@speech.wav \
  -F response_format=text
```

- A recording can be up to 4 hours long and 256 MiB large, or 25 MiB when the server listens on a network address.
- Recordings over 30 seconds are split into parts.

| Setting | Effect |
| --- | --- |
| `max_chunk_sec` (1 to 30) | Makes the parts shorter. Each is cut at its quietest point, and very short parts can split a word |
| `max_tokens` | Caps the words of each part, in tokens of the model. Without it a part gets up to 6.5 tokens for each second of audio, as the publisher sets it |

On the command line use `--set`. Over HTTP, use `control={"max_chunk_sec":10}`.

If a part of at least four seconds gives no text, Moonshine can split it at pauses and try each shorter piece once. Setting `max_tokens` disables this retry.

### Batch transcription

Give Moonshine up to 16 recordings at once. It returns one transcript per recording, in the order given.

```sh
multimodal run moonshine-streaming-tiny --in audio=speech.wav --in audio=speech.wav
```

### Subtitles and silence

Write subtitles with one time span for each part of the recording. `vad` gives the model only the speech, which helps with long silences and noise.

CLI:

```sh
multimodal run moonshine-streaming-tiny speech.wav -o speech.srt
```

HTTP:

```sh
curl -fsS http://127.0.0.1:8000/v1/audio/transcriptions \
  -F model=moonshine-streaming-tiny -F file=@speech.wav \
  -F vad=true -F response_format=srt
```

### Several requests at once

| `multimodal serve` on | Requests at once |
| --- | --- |
| GPU | Up to 16 |
| Linux x86-64 CPU | Up to 8 |
| Other CPUs | 1 |

- Further requests wait. Send them in parallel; there is nothing to set.
- On a GPU, requests transcribed together are rounded a little differently. Now and then a word differs from what the same recording gets on its own.
- While several are open it takes more memory than one request after another.

On a CPU the model computes on one thread per physical core, up to 8 (on a Mac, one for every two cores), unless `--threads` says otherwise. The [benchmarks](../benchmarks.md) use `multimodal serve --threads 8`, and `multimodal serve --device cpu` for the Mac CPU.

### Streaming

To see words as you speak, run `multimodal listen moonshine-streaming-tiny` or press the microphone on the [local page](../ui.md).

Print the transcript while it is decoded. Over HTTP, text arrives as `transcript.text.delta` events, then the whole transcript in `transcript.text.done`.

CLI:

```sh
multimodal run moonshine-streaming-tiny speech.wav --stream
```

HTTP:

```sh
curl -fsSN http://127.0.0.1:8000/v1/audio/transcriptions \
  -F model=moonshine-streaming-tiny -F file=@speech.wav \
  -F stream=true
```

For live audio, use the [WebSocket route](../server.md#websocket-speech-and-live-transcription) `/v1/audio/transcriptions/stream`. Send this message first, then 16 kHz mono float32 audio as it is recorded. A stream with more than 30 minutes of audio waiting is stopped.

```json
{"type":"session.config","session":{"model":"moonshine-streaming-tiny"}}
```

Live text arrives each time the speaker pauses, and at the latest after 20 seconds. If a word repeats across a cut, Moonshine may hold the next part while it checks the audio on both sides.

## Precisions and memory

Each size comes as `f32` (the default), `bf16`, `f16` and `q8_0`.

| Platform | Runs on |
| --- | --- |
| Linux x86-64 | CPU, an NVIDIA card (CUDA) or an AMD card (ROCm) |
| Linux ARM64 | CPU |
| Android phones | CPU |
| Apple silicon Macs | CPU or Metal |
| Windows | CPU or CUDA |
| iPhone | Metal: add `--device iphone` |

## Moonshine notes

### Many requests on a CPU

On Linux x86-64 a CPU server has one worker for each of its threads, up to 8, over one copy of the model.

- Recordings that arrive together go to different workers, which share the threads.
- A recording that is alone gets all the threads.
- To hold memory down, the workers share a limit on the audio they work on at once, and the extra ones free their memory when the load stops.

`--set lanes=1` keeps one worker:

```sh
multimodal serve --set lanes=1
```

It is read when the model loads, so give it to `serve`, or with every request, over HTTP as `lanes` or with `multimodal run ... --set lanes=1`.

[Build from source](../build.md)
