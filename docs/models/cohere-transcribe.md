# Cohere Transcribe 2.0

## Run it

Save a recording as `speech.wav` or download this sample.

```sh
curl -fsSL https://raw.githubusercontent.com/ggml-org/whisper.cpp/d2c6f05a46dacf663e357bcf0ed40f542a72825d/samples/jfk.wav -o speech.wav
```

Pull the model, then start [`multimodal serve`](../server.md) in another terminal for the HTTP examples.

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

### Chunking

By default, Cohere Transcribe cuts at quiet points and limits each chunk to 35 seconds. Use `fixed` for equal-length windows up to that limit, or `none` for an input that fits in one chunk.

```sh
multimodal run cohere-transcribe-2.0 talk.wav --set audio_chunk_mode=fixed --set audio_chunk_duration_sec=15
```

```sh
curl -fsS http://127.0.0.1:8000/v1/audio/transcriptions \
  -F model=cohere-transcribe-2.0 -F file=@talk.wav \
  -F 'control={"audio_chunk_mode":"fixed","audio_chunk_duration_sec":15}' -F response_format=text
```

### Batch transcription

Give Cohere Transcribe up to 16 recordings at once, such as `speech.wav` and `talk.wav`. It returns one transcript per recording, in the order given. JSON formats can include timestamps for each recording.

```sh
multimodal run cohere-transcribe-2.0 --in audio=speech.wav --in audio=talk.wav
```

```sh
curl -fsS http://127.0.0.1:8000/v1/audio/transcriptions \
  -F model=cohere-transcribe-2.0 -F file=@speech.wav -F file=@talk.wav \
  -F response_format=text
```

### Nano

Cohere Transcribe 2.0 Nano is a smaller model with the same options. Use `cohere-transcribe-2.0-nano` in place of `cohere-transcribe-2.0` in any command on this page.

```sh
multimodal pull cohere-transcribe-2.0-nano
multimodal run cohere-transcribe-2.0-nano speech.wav
```

```sh
curl -fsS http://127.0.0.1:8000/v1/audio/transcriptions \
  -F model=cohere-transcribe-2.0-nano -F file=@speech.wav \
  -F response_format=text
```

### Quantized packs

Add `:q8_0` or `:q4_k` to either model ID for a smaller pack.

```sh
multimodal pull cohere-transcribe-2.0:q4_k
multimodal run cohere-transcribe-2.0:q4_k speech.wav
```

```sh
curl -fsS http://127.0.0.1:8000/v1/audio/transcriptions \
  -F model=cohere-transcribe-2.0:q4_k -F file=@speech.wav \
  -F response_format=text
```

### Streaming

Print the transcript while it is decoded instead of after the whole recording. Over HTTP, text arrives as `transcript.text.delta` events, then the whole transcript in `transcript.text.done`.

For live audio, use the [transcription WebSocket](../server.md#websocket-speech-and-live-transcription). The model decodes complete audio windows as they arrive and flushes the last window when the input ends.

```sh
multimodal run cohere-transcribe-2.0 speech.wav --stream
```

```sh
curl -fsSN http://127.0.0.1:8000/v1/audio/transcriptions \
  -F model=cohere-transcribe-2.0 -F file=@speech.wav \
  -F stream=true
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

### Beam search

Set `beam_size` from 2 to 8 to keep that many candidate transcripts at each step. The default, 1, picks the most likely token at each step. With a beam, `length_penalty=1` divides each completed candidate's accumulated log probability by its token count. Set it to `0` to compare the accumulated scores directly. Use `max_tokens` to cap the generated tokens per chunk.

```sh
multimodal run cohere-transcribe-2.0 speech.wav --set beam_size=4
```

```sh
curl -fsS http://127.0.0.1:8000/v1/audio/transcriptions \
  -F model=cohere-transcribe-2.0 -F file=@speech.wav \
  -F beam_size=4 -F response_format=text
```

### Word timestamps

Ask for word timestamps to get each word's start and end in seconds. Chinese and Japanese words are the model's text pieces. The words come back with `verbose_json` and `json` output, and with the final `transcript.text.done` event of a stream.

```sh
multimodal run cohere-transcribe-2.0 speech.wav --set timestamps=word -o words.verbose_json
```

```sh
curl -fsS http://127.0.0.1:8000/v1/audio/transcriptions \
  -F model=cohere-transcribe-2.0 -F file=@speech.wav \
  -F 'timestamp_granularities[]=word' -F response_format=verbose_json -o words.verbose_json
```

### Coarse word timestamps

Set `word_timestamp_resolution=80` to use the model's CTC timestamps without the 10 ms boundary refinement.

```sh
multimodal run cohere-transcribe-2.0 speech.wav --set timestamps=word --set word_timestamp_resolution=80 -o words.json
```

```sh
curl -fsS http://127.0.0.1:8000/v1/audio/transcriptions \
  -F model=cohere-transcribe-2.0 -F file=@speech.wav -F 'timestamp_granularities[]=word' \
  -F 'control={"word_timestamp_resolution":80}' -F response_format=json -o words.json
```

### Subtitles

Write SRT subtitles with one cue per word. Use `.vtt` and `response_format=vtt` for WebVTT.

```sh
multimodal run cohere-transcribe-2.0 speech.wav --set timestamps=word -o speech.srt
```

```sh
curl -fsS http://127.0.0.1:8000/v1/audio/transcriptions \
  -F model=cohere-transcribe-2.0 -F file=@speech.wav \
  -F 'timestamp_granularities[]=word' -F response_format=srt -o speech.srt
```

### Forced alignment

Give the transcript you already have, and Cohere Transcribe times its words in the recording instead of transcribing it.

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

`cohere-transcribe-2.0` and `cohere-transcribe-2.0-nano` default to `bf16`. Each also accepts `q8_0` and `q4_k`. The `cohere-transcribe-2.0` packs download 4.3, 2.5 and 1.6 GB, and the Nano packs 0.9, 0.6 and 0.4 GB. Every pack runs on CPU, CUDA, ROCm and Metal. On an iPhone, use Nano or a `q8_0` or `q4_k` pack. The weights are Apache-2.0. [Licences](../licences.md)

[Build from source](../build.md) · [iPhone setup](../hardware/iphone.md#cohere-transcribe-20)
