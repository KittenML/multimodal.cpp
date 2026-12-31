# Nemotron 3.5 ASR speech-to-text

Nemotron 3.5 ASR transcribes speech in 40 language-locales, from recordings or from live audio as it arrives.

## Models

| Model | Precisions |
| --- | --- |
| `nemotron-3.5-asr-streaming` | `f32` (default), `f16`, `bf16`, `q8_0` |

The weights are [OpenMDW-1.1](https://huggingface.co/nvidia/nemotron-3.5-asr-streaming-0.6b). [Licences](../licences.md)

All four precisions run on:

| Platform | Runs on |
| --- | --- |
| Linux x86-64 | CPU, CUDA or ROCm |
| Linux ARM64 | CPU |
| Apple silicon Macs | CPU or Metal |
| iPhone | Metal: add `--device iphone` |
| Android phones | CPU |
| Windows | CPU or CUDA |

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

Give Nemotron a recording.

CLI:

```sh
multimodal run nemotron-3.5-asr-streaming speech.wav
```

HTTP:

```sh
curl -fsS http://127.0.0.1:8000/v1/audio/transcriptions \
  -F model=nemotron-3.5-asr-streaming -F file=@speech.wav \
  -F response_format=text
```

| Input | Limit |
| --- | --- |
| `multimodal run` and the HTTP API | Up to 4 hours long and 256 MiB large, or 25 MiB when the server listens on a network address |
| [WebSocket route](#streaming) | Up to four hours of audio in a session |

On the WebSocket route you can send audio faster than real time, with less than 30 minutes waiting, or 10 minutes with `"vad":true`.

### Batch transcription

Give Nemotron up to 16 recordings at once. It returns one transcript per recording, in the order given.

```sh
multimodal run nemotron-3.5-asr-streaming --in audio=speech.wav --in audio=speech.wav
```

### Streaming

Print the transcript while it is decoded. Over HTTP, text arrives as `transcript.text.delta` events, then the whole transcript in `transcript.text.done`.

CLI:

```sh
multimodal run nemotron-3.5-asr-streaming speech.wav --stream
```

HTTP:

```sh
curl -fsSN http://127.0.0.1:8000/v1/audio/transcriptions \
  -F model=nemotron-3.5-asr-streaming -F file=@speech.wav \
  -F stream=true
```

For live audio, use the [WebSocket route](../server.md#websocket-speech-and-live-transcription) `/v1/audio/transcriptions/stream`. Send this message first, then 16 kHz mono float32 audio as it is recorded. A stream that falls more than 30 minutes behind is stopped.

```json
{"type":"session.config","session":{"model":"nemotron-3.5-asr-streaming","control":{"num_lookahead_tokens":3}}}
```

### Latency

The model reads audio in chunks. `num_lookahead_tokens` sets the chunk:

| `num_lookahead_tokens` | `0` | `1` | `3` (default) | `6` | `13` |
| --- | --- | --- | --- | --- | --- |
| Chunk | 80 ms | 160 ms | 320 ms | 560 ms | 1120 ms |

Shorter chunks are less accurate. On live audio they also return text sooner.

CLI:

```sh
multimodal run nemotron-3.5-asr-streaming speech.wav --set num_lookahead_tokens=13
```

HTTP:

```sh
curl -fsS http://127.0.0.1:8000/v1/audio/transcriptions \
  -F model=nemotron-3.5-asr-streaming -F file=@speech.wav \
  -F 'control={"num_lookahead_tokens":13}' -F response_format=text
```

### Languages

Omit the language to detect it automatically, or set a locale such as `en-US` or `de-DE`. The [model card](https://huggingface.co/nvidia/nemotron-3.5-asr-streaming-0.6b) lists the locales.

CLI:

```sh
multimodal run nemotron-3.5-asr-streaming speech.wav --language en-US
```

HTTP:

```sh
curl -fsS http://127.0.0.1:8000/v1/audio/transcriptions \
  -F model=nemotron-3.5-asr-streaming -F file=@speech.wav \
  -F language=en-US -F response_format=text
```

With automatic detection, the model marks the language it hears with a tag such as `<en-US>`. Set `strip_lang_tags` to `false` to keep the tags in the transcript.

```sh
multimodal run nemotron-3.5-asr-streaming speech.wav --set strip_lang_tags=false
```

### Word timestamps

Ask for word timestamps to get each word's start and end in seconds.

CLI:

```sh
multimodal run nemotron-3.5-asr-streaming speech.wav --set timestamps=word -o words.verbose_json
```

HTTP:

```sh
curl -fsS http://127.0.0.1:8000/v1/audio/transcriptions \
  -F model=nemotron-3.5-asr-streaming -F file=@speech.wav \
  -F 'timestamp_granularities[]=word' -F response_format=verbose_json -o words.verbose_json
```

### Several at once

| `multimodal serve` on | Uploads and live sessions at once |
| --- | --- |
| NVIDIA or AMD GPU with `f32` | Up to 32 |
| NVIDIA GPU with `q8_0` | Up to 32 |
| NVIDIA GPU of compute capability 8.9 (RTX 40 series), or AMD gfx1100 (RX 7900 series), with `f16` or `bf16` | Up to 32 |
| Any other GPU case, a CPU or a Mac | 1 |

- More wait in line. A live session holds its place until it ends.
- With `f32` on the GPU, one recording takes about 3.1 GB, and many at once take up to about 5.3 GB.
- Decoded audio waits in main memory, about 230 MB for each hour.
- A long recording can differ in a few words when others run beside it.

## Precisions and memory

```sh
multimodal run nemotron-3.5-asr-streaming:q8_0 speech.wav
```

| Tag | Download | What it stores |
|---|---|---|
| `f32` | 2.6 GB | The publisher's weights, bit for bit |
| `f16`, `bf16` | 1.3 GB | 16-bit matrices |
| `q8_0` | 0.8 GB | 8-bit linear and LSTM matrices, 16-bit convolutions |

## Nemotron ASR notes

- With Metal, matrix maths runs in 16-bit.
- On CUDA, `f32` matrix maths uses the card's TF32 mode, which can move a word time by 80 ms or change a close word.
- `NVIDIA_TF32_OVERRIDE=0` turns it off in NVIDIA's libraries, but not in all of ggml's own kernels.

[Build from source](../build.md)
