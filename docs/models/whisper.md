# Whisper large-v3-turbo

## Run it

Save a recording as `speech.wav` or download this sample.

```sh
curl -fsSL https://raw.githubusercontent.com/ggml-org/whisper.cpp/d2c6f05a46dacf663e357bcf0ed40f542a72825d/samples/jfk.wav -o speech.wav
```

Pull the model, then start [`multimodal serve`](../server.md) in another terminal for the HTTP examples.

```sh
multimodal pull whisper-large-v3-turbo
multimodal serve
```

### Transcription

Use a local audio recording to generate a plain-text transcript. The model also answers to `whisper-1`, the name OpenAI clients send.

```sh
multimodal run whisper-large-v3-turbo speech.wav
```

```sh
curl -fsS http://127.0.0.1:8000/v1/audio/transcriptions \
  -F model=whisper-large-v3-turbo -F file=@speech.wav \
  -F response_format=text
```

### Languages

Set a language hint, such as `en` for English.

```sh
multimodal run whisper-large-v3-turbo speech.wav --language en
```

```sh
curl -fsS http://127.0.0.1:8000/v1/audio/transcriptions \
  -F model=whisper-large-v3-turbo -F file=@speech.wav \
  -F language=en -F response_format=text
```

### Prompting

Supply context for the beginning of the recording.

```sh
multimodal run whisper-large-v3-turbo speech.wav --set prompt=Kennedy
```

```sh
curl -fsS http://127.0.0.1:8000/v1/audio/transcriptions \
  -F model=whisper-large-v3-turbo -F file=@speech.wav \
  -F prompt=Kennedy -F response_format=text
```

### Segment timestamps

Request start and end times for each segment in verbose JSON.

```sh
multimodal run whisper-large-v3-turbo speech.wav --set timestamps=segment -o speech.verbose_json
```

```sh
curl -fsS http://127.0.0.1:8000/v1/audio/transcriptions \
  -F model=whisper-large-v3-turbo -F file=@speech.wav \
  -F 'timestamp_granularities[]=segment' -F response_format=verbose_json -o speech.verbose_json
```

### Subtitles

Write SRT subtitles from segment timestamps. Use `.vtt` and `response_format=vtt` for WebVTT.

```sh
multimodal run whisper-large-v3-turbo speech.wav --set timestamps=segment -o speech.srt
```

```sh
curl -fsS http://127.0.0.1:8000/v1/audio/transcriptions \
  -F model=whisper-large-v3-turbo -F file=@speech.wav \
  -F 'timestamp_granularities[]=segment' -F response_format=srt -o speech.srt
```

### Streaming

Linux CPU can return text events from an uploaded recording. How soon partial text arrives depends on the backend.

```sh
multimodal run whisper-large-v3-turbo speech.wav --stream
```

```sh
curl -fsSN http://127.0.0.1:8000/v1/audio/transcriptions \
  -F model=whisper-large-v3-turbo -F file=@speech.wav \
  -F stream=true
```

### Translation

Save a Spanish recording as `spanish.wav` to request English output. Turbo can return the original language.

```sh
multimodal run whisper-large-v3-turbo spanish.wav --language es --task translate
```

```sh
curl -fsS http://127.0.0.1:8000/v1/audio/translations \
  -F model=whisper-large-v3-turbo -F file=@spanish.wav \
  -F language=es -F response_format=text
```

### Weight precision

Choose a precision with a model suffix. Pull `whisper-large-v3-turbo:q8_0` before requesting it over HTTP.

```sh
multimodal run whisper-large-v3-turbo:q8_0 speech.wav
```

```sh
curl -fsS http://127.0.0.1:8000/v1/audio/transcriptions \
  -F model=whisper-large-v3-turbo:q8_0 -F file=@speech.wav -F response_format=text
```

### Word timestamps

Start the [standalone Whisper server](../build.md#development-builds) with `"word_timestamps": true` and `"flash_attention": false` in the model's `server.json` options. Word timestamps remain unverified on ROCm.

```sh
curl -fsS http://127.0.0.1:8000/v1/audio/transcriptions \
  -F model=whisper-turbo -F file=@speech.wav -F response_format=verbose_json \
  -F 'timestamp_granularities[]=word' -o words.verbose_json
```

## Precisions and memory

Available tags are `f16` (default), `f32`, `bf16`, `q8_0` and `q4_k`. F16 used about 2.4 GB of CUDA device memory and 1.9 GB of process memory with Metal. See `multimodal show whisper-large-v3-turbo` for other memory figures.

[Build from source](../build.md) · [iPhone setup](../hardware/iphone.md)
