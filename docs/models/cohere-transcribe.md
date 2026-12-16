# Cohere Transcribe 2.0

Experimental.

## Run it

Save a recording as `speech.wav` or download this sample.

```sh
curl -fsSL https://raw.githubusercontent.com/ggml-org/whisper.cpp/d2c6f05a46dacf663e357bcf0ed40f542a72825d/samples/jfk.wav -o speech.wav
```

Build the runner using the [source setup](../build.md#cohere-transcribe), which also sets `MULTIMODAL_RUNNER_DIR` to the directory containing the built server. Pull the model, then start [`multimodal serve`](../server.md) in another terminal for the HTTP examples.

```sh
multimodal pull cohere-transcribe-2.0
multimodal serve
```

### Transcription

Give Cohere Transcribe a recording.

```sh
multimodal run cohere-transcribe-2.0 speech.wav
```

```sh
curl -fsS http://127.0.0.1:8000/v1/audio/transcriptions \
  -F model=cohere-transcribe-2.0 -F file=@speech.wav \
  -F response_format=text
```

### Long recordings

Give Cohere Transcribe a recording of any length, such as a talk saved as `talk.wav`. It transcribes long recordings in chunks and returns one transcript.

```sh
multimodal run cohere-transcribe-2.0 talk.wav
```

```sh
curl -fsS http://127.0.0.1:8000/v1/audio/transcriptions \
  -F model=cohere-transcribe-2.0 -F file=@talk.wav \
  -F response_format=text
```

### Languages

Omit the language to detect it automatically, or set one such as `en` for English. The supported codes are `ar`, `de`, `el`, `en`, `es`, `fr`, `it`, `ja`, `ko`, `nl`, `pl`, `pt`, `vi` and `zh`.

```sh
multimodal run cohere-transcribe-2.0 speech.wav --language en
```

```sh
curl -fsS http://127.0.0.1:8000/v1/audio/transcriptions \
  -F model=cohere-transcribe-2.0 -F file=@speech.wav \
  -F language=en -F response_format=text
```

### Transcript mode

Choose `verbatim` (default) or `clean` output.

```sh
multimodal run cohere-transcribe-2.0 speech.wav --set transcript_mode=clean
```

```sh
curl -fsS http://127.0.0.1:8000/v1/audio/transcriptions \
  -F model=cohere-transcribe-2.0 -F file=@speech.wav \
  -F 'control={"transcript_mode":"clean"}' -F response_format=text
```

## Precisions and memory

`cohere-transcribe-2.0` runs the `bf16` pack on CPU, CUDA, ROCm and Metal. The weights are Apache-2.0. [Licences](../licences.md)

[Build from source](../build.md)
