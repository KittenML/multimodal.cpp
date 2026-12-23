# Nemotron 3.5 ASR

Nemotron 3.5 ASR transcribes speech in 40 language-locales, from recordings or from live audio as it arrives.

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

Give Nemotron a recording. `multimodal run` and the HTTP API take files up to 25 MB, about 13 minutes of 16 kHz WAV. Send longer audio, up to four hours, over the [WebSocket route](#streaming). Send it faster than real time with less than 30 minutes waiting, because `multimodal serve` ends a session after one hour.

```sh
multimodal run nemotron-3.5-asr-streaming speech.wav
```

```sh
curl -fsS http://127.0.0.1:8000/v1/audio/transcriptions \
  -F model=nemotron-3.5-asr-streaming -F file=@speech.wav \
  -F response_format=text
```

### Batch transcription

Give Nemotron up to 16 recordings at once. It returns one transcript per recording, in the order given.

```sh
multimodal run nemotron-3.5-asr-streaming --in audio=speech.wav --in audio=speech.wav
```

### Streaming

Print the transcript while it is decoded. Over HTTP, text arrives as `transcript.text.delta` events, then the whole transcript in `transcript.text.done`.

```sh
multimodal run nemotron-3.5-asr-streaming speech.wav --stream
```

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

The model reads audio in chunks. `num_lookahead_tokens` sets the chunk: `0`, `1`, `3` (default), `6` or `13` for 80, 160, 320, 560 or 1120 ms. Shorter chunks are less accurate. On live audio they also return text sooner.

```sh
multimodal run nemotron-3.5-asr-streaming speech.wav --set num_lookahead_tokens=13
```

```sh
curl -fsS http://127.0.0.1:8000/v1/audio/transcriptions \
  -F model=nemotron-3.5-asr-streaming -F file=@speech.wav \
  -F 'control={"num_lookahead_tokens":13}' -F response_format=text
```

### Languages

Omit the language to detect it automatically, or set a locale such as `en-US` or `de-DE`. The [model card](https://huggingface.co/nvidia/nemotron-3.5-asr-streaming-0.6b) lists the locales.

```sh
multimodal run nemotron-3.5-asr-streaming speech.wav --language en-US
```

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

```sh
multimodal run nemotron-3.5-asr-streaming speech.wav --set timestamps=word -o words.verbose_json
```

```sh
curl -fsS http://127.0.0.1:8000/v1/audio/transcriptions \
  -F model=nemotron-3.5-asr-streaming -F file=@speech.wav \
  -F 'timestamp_granularities[]=word' -F response_format=verbose_json -o words.verbose_json
```

### Several at once

On an NVIDIA GPU, `multimodal serve` transcribes up to 32 uploads and live sessions at once. More wait in line. A live session holds its place until it ends. On a CPU it takes one request after another.

A long recording can differ in a few words when others run beside it.

## Precisions and memory

`nemotron-3.5-asr-streaming` is `f32` and downloads about 2.6 GB. It runs on Linux x86-64, on a CPU or with CUDA. On CUDA it takes about 3.1 GB for one recording and up to 4.4 GB for 32 at once with the default lookahead. On CUDA, matrix maths uses the card's TF32 mode, which can move a word time by 80 ms or change a close word. `NVIDIA_TF32_OVERRIDE=0` turns it off in NVIDIA's libraries, but not in all of ggml's own kernels. The weights are [OpenMDW-1.1](https://huggingface.co/nvidia/nemotron-3.5-asr-streaming-0.6b). [Licences](../licences.md)

[Build from source](../build.md)
