# KittenASR speech-to-text

## Run it

Save a recording as `speech.wav` or download this sample.

```sh
curl -fsSL https://raw.githubusercontent.com/ggml-org/whisper.cpp/d2c6f05a46dacf663e357bcf0ed40f542a72825d/samples/jfk.wav -o speech.wav
```

Pull the model, then start [`multimodal serve`](../server.md) in another terminal for the HTTP examples.

```sh
multimodal pull kitten-asr-tiny
multimodal pull kitten-asr-small-enhanced
multimodal serve
```

### Transcription

Use Tiny, Small Enhanced or Medium Enhanced to transcribe a recording.

```sh
multimodal run kitten-asr-tiny speech.wav
```

```sh
curl -fsS http://127.0.0.1:8000/v1/audio/transcriptions \
  -F model=kitten-asr-tiny -F file=@speech.wav \
  -F response_format=text
```

### Languages and prompting

On a Linux CPU, set a language hint such as `en`, or give a name that the recording uses. With Medium Enhanced, a prompt can make the model leave out text.

```sh
multimodal run kitten-asr-tiny speech.wav --language en --set prompt=Kennedy
```

```sh
curl -fsS http://127.0.0.1:8000/v1/audio/transcriptions \
  -F model=kitten-asr-tiny -F file=@speech.wav \
  -F language=en -F prompt=Kennedy -F response_format=text
```

### Subtitles

Write SRT subtitles, or use `.vtt` and `response_format=vtt` for WebVTT. The lines follow the pauses in the recording and can be off by about a second. A recording of pure silence (all zeros) gives an empty transcript.

```sh
multimodal run kitten-asr-small-enhanced speech.wav -o speech.srt
```

```sh
curl -fsS http://127.0.0.1:8000/v1/audio/transcriptions \
  -F model=kitten-asr-small-enhanced -F file=@speech.wav \
  -F response_format=srt -o speech.srt
```

### Annotations

Small Enhanced and Medium Enhanced also write down emotion, delivery, emphasis, pauses, sounds and the accent. Ask for verbose JSON and read `enrich_text`, `word_level_annotations` and `accent` in each segment.

```sh
multimodal run kitten-asr-small-enhanced speech.wav -o speech.verbose_json
```

```sh
curl -fsS http://127.0.0.1:8000/v1/audio/transcriptions \
  -F model=kitten-asr-small-enhanced -F file=@speech.wav \
  -F response_format=verbose_json -o speech.verbose_json
```

### Live audio

For your microphone, use `multimodal listen kitten-asr-tiny`. From a program, use the [WebSocket route](../server.md#websocket-speech-and-live-transcription) `/v1/audio/transcriptions/stream` and send this message first.

```json
{"type":"session.config","session":{"model":"kitten-asr-tiny"}}
```

On an NVIDIA GPU with `bf16`, `multimodal serve` keeps up to eight live sessions and uploads open for each model, and computes one at a time. More wait, and a live session holds its place until it ends. Text arrives later with several open, and beside a large upload the last words can be more than 15 seconds late.

### Long recordings

A recording over 60 seconds is cut at quiet moments and comes back as one transcript. With Metal or `stream=true`, parts are up to 60 seconds.

```sh
multimodal run kitten-asr-small-enhanced long.wav --set max_chunk_sec=16 --set parallel_chunks=8
```

```sh
curl -fsS http://127.0.0.1:8000/v1/audio/transcriptions \
  -F model=kitten-asr-small-enhanced -F file=@long.wav \
  -F 'control={"max_chunk_sec":16,"parallel_chunks":8}' -F response_format=text
```

| Setting | What it does | Default |
|---|---|---|
| `max_chunk_sec` | Longest part, 10 to 300 seconds, for a recording of up to 600 seconds. Long parts can lose repeated phrases | about 30 |
| `parallel_chunks` | Parts decoded together, 1 to 16. Fewer save GPU memory. More than 4 helps only with `max_chunk_sec` | 4; 1 with Metal |
| `vad` | Skips silence, and transcribes each stretch of speech by itself. Over HTTP, send it as a form field | false |

## Precisions and memory

Choose a precision with a suffix, such as `kitten-asr-tiny:int8`.

| Memory on a CPU / GPU | `bf16` (default) | `int8` | `int4` |
|---|---|---|---|
| `kitten-asr-tiny` | 1.4 / 1.9 GB | 1.2 / 1.6 GB | 0.9 / 1.5 GB |
| `kitten-asr-small-enhanced` | 2.1 / 2.9 GB | 1.9 / 2.2 GB | 1.5 / 1.9 GB |
| `kitten-asr-medium-enhanced` | 4.4 / 5.2 GB | 4.3 / 3.4 GB | 2.9 / 2.8 GB |

Four parts at once take up to 0.8 GB more GPU memory with Medium Enhanced; when memory is short, parts run singly. With Metal, `bf16` peaks at about 1.4, 2.0 and 4.5 GB. On NVIDIA, start the server with `KITTEN_ASR_CONV_GROUP_CHUNKS=8` to save about 450 MiB, at the cost of small changes in a few transcripts.

Small Enhanced is Apache-2.0. The publisher lists no licence for the other two. [Licences](../licences.md) · [Build from source](../build.md)
