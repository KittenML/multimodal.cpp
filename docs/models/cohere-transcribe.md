# Cohere Transcribe 2.0 speech-to-text

Cohere Transcribe 2.0 writes down what is said in a recording.

## Models

| Model | Precisions | Download |
| --- | --- | --- |
| `cohere-transcribe-2.0` | `bf16` (default), `q8_0`, `q4_k` | 4.3, 2.5, 1.6 GB |
| `cohere-transcribe-2.0-nano` | `bf16` (default), `q8_0`, `q4_k` | 0.9, 0.6, 0.4 GB |

The weights are Apache-2.0. [Licences](../licences.md)

## Run it

Save a recording as `speech.wav` or download this sample.

```sh
curl -fsSL https://raw.githubusercontent.com/ggml-org/whisper.cpp/d2c6f05a46dacf663e357bcf0ed40f542a72825d/samples/jfk.wav -o speech.wav
```

In PowerShell, use `curl.exe` to download the sample.

```powershell
curl.exe -fsSL https://raw.githubusercontent.com/ggml-org/whisper.cpp/d2c6f05a46dacf663e357bcf0ed40f542a72825d/samples/jfk.wav -o speech.wav
```

Pull the model, then start [`multimodal serve`](../server.md) in another terminal for the HTTP examples.

```sh
multimodal pull cohere-transcribe-2.0
multimodal serve
```

### Transcription

Give Cohere Transcribe a recording.

CLI:

```sh
multimodal run cohere-transcribe-2.0 speech.wav
```

HTTP:

```sh
curl -fsS http://127.0.0.1:8000/v1/audio/transcriptions \
  -F model=cohere-transcribe-2.0 -F file=@speech.wav \
  -F response_format=text
```

In PowerShell, send the request on one line.

```powershell
curl.exe -fsS http://127.0.0.1:8000/v1/audio/transcriptions -F model=cohere-transcribe-2.0 -F file=@speech.wav -F response_format=text
```

### Long recordings

Give Cohere Transcribe a recording of any length, such as a talk saved as `talk.wav`. It transcribes long recordings in chunks and returns one transcript.

CLI:

```sh
multimodal run cohere-transcribe-2.0 talk.wav
```

HTTP:

```sh
curl -fsS http://127.0.0.1:8000/v1/audio/transcriptions \
  -F model=cohere-transcribe-2.0 -F file=@talk.wav \
  -F response_format=text
```

### Batch transcription

Give Cohere Transcribe up to 16 recordings at once, such as `speech.wav` and `talk.wav`. It returns one transcript per recording, in the order given.

CLI:

```sh
multimodal run cohere-transcribe-2.0 --in audio=speech.wav --in audio=talk.wav
```

HTTP:

```sh
curl -fsS http://127.0.0.1:8000/v1/audio/transcriptions \
  -F model=cohere-transcribe-2.0 -F file=@speech.wav -F file=@talk.wav \
  -F response_format=text
```

### Nano

Cohere Transcribe 2.0 Nano is a smaller model with the same options. Use `cohere-transcribe-2.0-nano` in place of `cohere-transcribe-2.0` in any command on this page.

CLI:

```sh
multimodal pull cohere-transcribe-2.0-nano
multimodal run cohere-transcribe-2.0-nano speech.wav
```

HTTP:

```sh
curl -fsS http://127.0.0.1:8000/v1/audio/transcriptions \
  -F model=cohere-transcribe-2.0-nano -F file=@speech.wav \
  -F response_format=text
```

### Quantized packs

If you request a precision explicitly, JSON transcriptions include it in `effective.model`.

Add `:q8_0` or `:q4_k` to either model ID for a smaller pack.

CLI:

```sh
multimodal pull cohere-transcribe-2.0:q4_k
multimodal run cohere-transcribe-2.0:q4_k speech.wav
```

HTTP:

```sh
curl -fsS http://127.0.0.1:8000/v1/audio/transcriptions \
  -F model=cohere-transcribe-2.0:q4_k -F file=@speech.wav \
  -F response_format=text
```

### Streaming

Print the transcript while it is decoded instead of after the whole recording. Over HTTP, text arrives as `transcript.text.delta` events, then the whole transcript in `transcript.text.done`.

CLI:

```sh
multimodal run cohere-transcribe-2.0 speech.wav --stream
```

HTTP:

```sh
curl -fsSN http://127.0.0.1:8000/v1/audio/transcriptions \
  -F model=cohere-transcribe-2.0 -F file=@speech.wav \
  -F stream=true
```

### Languages

Omit the language to detect it automatically, or set one such as `en` for English. The supported codes are `ar`, `de`, `el`, `en`, `es`, `fr`, `it`, `ja`, `ko`, `nl`, `pl`, `pt`, `vi` and `zh`.

CLI:

```sh
multimodal run cohere-transcribe-2.0 speech.wav --language en
```

HTTP:

```sh
curl -fsS http://127.0.0.1:8000/v1/audio/transcriptions \
  -F model=cohere-transcribe-2.0 -F file=@speech.wav \
  -F language=en -F response_format=text
```

### Transcript mode

Choose `verbatim` (default) or `clean` output.

CLI:

```sh
multimodal run cohere-transcribe-2.0 speech.wav --set transcript_mode=clean
```

HTTP:

```sh
curl -fsS http://127.0.0.1:8000/v1/audio/transcriptions \
  -F model=cohere-transcribe-2.0 -F file=@speech.wav \
  -F 'control={"transcript_mode":"clean"}' -F response_format=text
```

### Beam search

Set `beam_size` from 2 to 8 to weigh that many candidate transcripts at each step and return the most likely one. The default, 1, picks the most likely token at each step.

CLI:

```sh
multimodal run cohere-transcribe-2.0 speech.wav --set beam_size=4
```

HTTP:

```sh
curl -fsS http://127.0.0.1:8000/v1/audio/transcriptions \
  -F model=cohere-transcribe-2.0 -F file=@speech.wav \
  -F beam_size=4 -F response_format=text
```

### Word timestamps

Ask for word timestamps to get each word's start and end in seconds. Chinese and Japanese words are the model's text pieces.

CLI:

```sh
multimodal run cohere-transcribe-2.0 speech.wav --set timestamps=word -o words.verbose_json
```

HTTP:

```sh
curl -fsS http://127.0.0.1:8000/v1/audio/transcriptions \
  -F model=cohere-transcribe-2.0 -F file=@speech.wav \
  -F 'timestamp_granularities[]=word' -F response_format=verbose_json -o words.verbose_json
```

For subtitles with one cue per word, write SRT or VTT instead.

CLI:

```sh
multimodal run cohere-transcribe-2.0 speech.wav --set timestamps=word -o words.srt
```

HTTP:

```sh
curl -fsS http://127.0.0.1:8000/v1/audio/transcriptions \
  -F model=cohere-transcribe-2.0 -F file=@speech.wav \
  -F 'timestamp_granularities[]=word' -F response_format=srt -o words.srt
```

### Forced alignment

Give the transcript you already have, and Cohere Transcribe times its words in the recording instead of transcribing it.

CLI:

```sh
multimodal run cohere-transcribe-2.0 speech.wav --set timestamps=word \
  --set 'align_text=And so, my fellow Americans, ask not what your country can do for you, ask what you can do for your country.' \
  -o aligned.verbose_json
```

HTTP:

```sh
curl -fsS http://127.0.0.1:8000/v1/audio/transcriptions \
  -F model=cohere-transcribe-2.0 -F file=@speech.wav -F 'timestamp_granularities[]=word' \
  -F 'control={"align_text":"And so, my fellow Americans, ask not what your country can do for you, ask what you can do for your country."}' \
  -F response_format=verbose_json -o aligned.verbose_json
```

## Precisions and memory

- Every pack runs on CPU, CUDA, ROCm and Metal.
- On an iPhone, use Nano or a `q8_0` or `q4_k` pack.

[Build from source](../build.md) · [iPhone setup](../hardware/iphone.md)
