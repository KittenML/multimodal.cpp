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

### Languages

On Linux CPU, set a language hint such as `en` for an English recording.

```sh
multimodal run kitten-asr-tiny speech.wav --language en
```

```sh
curl -fsS http://127.0.0.1:8000/v1/audio/transcriptions \
  -F model=kitten-asr-tiny -F file=@speech.wav \
  -F language=en -F response_format=text
```

### Prompting

Provide context such as a name mentioned in the recording. Small Enhanced and Medium Enhanced use the prompt to help spell names and terms.
A prompt helps with names and terms, not with instructions. Write it in the language of the recording.
A recording with nobody speaking gives an empty transcript.

```sh
multimodal run kitten-asr-tiny speech.wav --set prompt=Kennedy
```

```sh
curl -fsS http://127.0.0.1:8000/v1/audio/transcriptions \
  -F model=kitten-asr-tiny -F file=@speech.wav \
  -F prompt=Kennedy -F response_format=text
```

### Reference transcript

If you already have the words of a recording, give them to Small Enhanced or Medium Enhanced as `reference_transcript`. The model follows them and marks how they were said.

```sh
multimodal run kitten-asr-small-enhanced speech.wav \
  --set reference_transcript='And so, my fellow Americans, ask not what your country can do for you, ask what you can do for your country.'
```

```sh
curl -fsS http://127.0.0.1:8000/v1/audio/transcriptions \
  -F model=kitten-asr-small-enhanced -F file=@speech.wav \
  -F 'control={"reference_transcript":"And so, my fellow Americans, ask not what your country can do for you, ask what you can do for your country."}' \
  -F response_format=verbose_json
```

It works for a recording of up to 60 seconds, without `vad`. For one of up to 300 seconds, also set `max_chunk_sec` to its length or more.

### Timestamps and subtitles

Save the transcript as `.srt` or `.vtt` for subtitles. The model does not time its words: the lines are timed by the pauses in the recording and can be off by about a second. With `.verbose_json` and `response_format=verbose_json` the transcript has one segment for a recording of up to 60 seconds, and one for every chunk of a [longer one](#long-recordings). If every audio sample is zero, the transcript is empty and has no segments.

```sh
multimodal run kitten-asr-small-enhanced speech.wav --set timestamps=segment -o speech.srt
```

```sh
curl -fsS http://127.0.0.1:8000/v1/audio/transcriptions \
  -F model=kitten-asr-small-enhanced -F file=@speech.wav \
  -F 'timestamp_granularities[]=segment' -F response_format=srt -o speech.srt
```

### Long recordings

A recording over 60 seconds is cut at quiet moments into chunks of about 30 seconds and comes back as one transcript. With Metal and with `stream=true`, chunks have up to 60 seconds.

```sh
multimodal run kitten-asr-small-enhanced long.wav
```

```sh
curl -fsS http://127.0.0.1:8000/v1/audio/transcriptions \
  -F model=kitten-asr-small-enhanced -F file=@long.wav -F response_format=text
```

Set the chunk length with `max_chunk_sec` (10–300) for a recording of up to 600 seconds. Long chunks can lose repeated phrases. Four chunks are decoded together (one with Metal), which takes 0.6 GB (NVIDIA) to 0.8 GB (AMD) more GPU memory with Medium Enhanced until the transcript is done. Change that with `parallel_chunks` (1–16); more than 4 only helps together with `max_chunk_sec`. When the GPU memory is short, or with `stream=true`, chunks are decoded one at a time. With `vad=true`, every stretch of speech is transcribed by itself, and only one of over 60 seconds is cut into chunks. With `max_chunk_sec`, one longer than that is cut.

```sh
multimodal run kitten-asr-small-enhanced long.wav --set max_chunk_sec=16 --set parallel_chunks=8
```

```sh
curl -fsS http://127.0.0.1:8000/v1/audio/transcriptions \
  -F model=kitten-asr-small-enhanced -F file=@long.wav \
  -F 'control={"max_chunk_sec":16,"parallel_chunks":8}' -F response_format=text
```

### Annotations

Use Small Enhanced or Medium Enhanced with verbose JSON to get emotion, delivery, emphasis, pauses, sounds and the accent. Each segment carries them in `word_level_annotations`, `enrich_text` (the text with markers) and `accent`. `text`, `.txt`, `.srt` and `.vtt` stay plain.

```sh
multimodal run kitten-asr-small-enhanced speech.wav -o speech.verbose_json
```

```sh
curl -fsS http://127.0.0.1:8000/v1/audio/transcriptions \
  -F model=kitten-asr-small-enhanced -F file=@speech.wav \
  -F response_format=verbose_json -o speech.verbose_json
```

### Live audio

Send audio as it is recorded over the [live transcription WebSocket](../server.md#websocket-speech-and-live-transcription). Start the session with one of the KittenASR model IDs.

```json
{"type":"session.config","session":{"model":"kitten-asr-tiny"}}
```

On an NVIDIA GPU with the default `bf16`, `multimodal serve` keeps up to eight live sessions and uploads open at once for each model. More wait in line. A live session holds its place until it ends. The model computes one of them at a time, so with several open the text arrives later. Beside a large upload, the last words of a live session can come more than 15 seconds late.

## Precisions and memory

`kitten-asr-tiny`, `kitten-asr-small-enhanced` and `kitten-asr-medium-enhanced` default to `bf16`. Each also accepts `int8` (Q8_0 weights) and `int4` (a Q4_K_M decoder with a Q8_0 audio encoder). With Metal, peak process memory in `bf16` for Tiny, Small Enhanced and Medium Enhanced was about 1.4, 2.0 and 4.5 GB. The publisher lists no weight licence. [Licences](../licences.md)

On NVIDIA, starting the server with `KITTEN_ASR_CONV_GROUP_CHUNKS=8` saves about 450 MiB of GPU memory, but a few transcripts change slightly.

[Build from source](../build.md)
