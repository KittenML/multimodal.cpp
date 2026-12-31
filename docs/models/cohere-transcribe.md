# Cohere Transcribe 2.0 speech-to-text

## Run it

Save a recording as `speech.wav` or download this sample. In PowerShell, write `curl.exe` for `curl`, and each command on one line.

```sh
curl -fsSL https://raw.githubusercontent.com/ggml-org/whisper.cpp/d2c6f05a46dacf663e357bcf0ed40f542a72825d/samples/jfk.wav -o speech.wav
```

Pull the model, then start [`multimodal serve`](../server.md) in another terminal for the HTTP examples.

```sh
multimodal pull cohere-transcribe-2.0
multimodal serve
```

### Transcription

Give Cohere Transcribe a recording of any length.

```sh
multimodal run cohere-transcribe-2.0 speech.wav
```

```sh
curl -fsS http://127.0.0.1:8000/v1/audio/transcriptions \
  -F model=cohere-transcribe-2.0 -F file=@speech.wav \
  -F response_format=text
```

### Nano

Cohere Transcribe 2.0 Nano is a smaller model with the same options. Use its name in any command on this page.

```sh
multimodal pull cohere-transcribe-2.0-nano
multimodal run cohere-transcribe-2.0-nano speech.wav
```

### Batch transcription

Give up to 16 recordings at once. You get one transcript for each, in the order given.

```sh
multimodal run cohere-transcribe-2.0 --in audio=speech.wav --in audio=talk.wav
```

```sh
curl -fsS http://127.0.0.1:8000/v1/audio/transcriptions \
  -F model=cohere-transcribe-2.0 -F file=@speech.wav -F file=@talk.wav \
  -F response_format=text
```

### Streaming

Print the transcript while it is decoded. Over HTTP, text arrives as `transcript.text.delta` events.

```sh
multimodal run cohere-transcribe-2.0 speech.wav --stream
```

```sh
curl -fsSN http://127.0.0.1:8000/v1/audio/transcriptions \
  -F model=cohere-transcribe-2.0 -F file=@speech.wav \
  -F stream=true
```

### Languages

The language is detected. You can also set `ar`, `de`, `el`, `en`, `es`, `fr`, `it`, `ja`, `ko`, `nl`, `pl`, `pt`, `vi` or `zh`.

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

### Beam search

Set `beam_size` from 2 to 8 to compare that many transcripts at each step. The default is 1.

```sh
multimodal run cohere-transcribe-2.0 speech.wav --set beam_size=4
```

```sh
curl -fsS http://127.0.0.1:8000/v1/audio/transcriptions \
  -F model=cohere-transcribe-2.0 -F file=@speech.wav \
  -F beam_size=4 -F response_format=text
```

### Word timestamps

Get the start and end of each word in seconds. For subtitles with one word at a time, use `-o words.srt` or `response_format=srt`. In Chinese and Japanese, a "word" is a piece of text.

```sh
multimodal run cohere-transcribe-2.0 speech.wav --set timestamps=word -o words.verbose_json
```

```sh
curl -fsS http://127.0.0.1:8000/v1/audio/transcriptions \
  -F model=cohere-transcribe-2.0 -F file=@speech.wav \
  -F 'timestamp_granularities[]=word' -F response_format=verbose_json -o words.verbose_json
```

### Forced alignment

Give the transcript you already have, and Cohere Transcribe times its words in the recording.

```sh
multimodal run cohere-transcribe-2.0 speech.wav --set timestamps=word \
  --set 'align_text=And so, my fellow Americans, ask not what your country can do for you, ask what you can do for your country.' \
  -o aligned.verbose_json
```

```sh
curl -fsS http://127.0.0.1:8000/v1/audio/transcriptions \
  -F model=cohere-transcribe-2.0 -F file=@speech.wav -F 'timestamp_granularities[]=word' \
  -F 'control={"align_text":"And so, my fellow Americans, ask not what your country can do for you, ask what you can do for your country."}' \
  -F response_format=verbose_json -o aligned.verbose_json
```

## Precisions and memory

Choose a precision with a suffix, such as `cohere-transcribe-2.0:q4_k`.

| Model | Precision | Download | Memory on a CPU | On a GPU |
| --- | --- | --- | --- | --- |
| `cohere-transcribe-2.0` | `bf16` (default) | 4.3 GB | 4.3 GB | 5 to 5.8 GB |
| | `q8_0` | 2.5 GB | 2.7 GB | 3.3 to 4.1 GB |
| | `q4_k` | 1.6 GB | 1.8 GB | 2.5 to 3.3 GB |
| `cohere-transcribe-2.0-nano` | `bf16` (default) | 0.9 GB | 1.1 GB | 1.6 to 2.5 GB |
| | `q8_0` | 0.6 GB | 0.8 GB | 1.3 to 2.1 GB |
| | `q4_k` | 0.4 GB | 0.6 GB | 1.1 to 2 GB |

On an [iPhone](../hardware/iphone.md), use Nano, `q8_0` or `q4_k`. The weights are Apache-2.0. [Licences](../licences.md) · [Build from source](../build.md)
