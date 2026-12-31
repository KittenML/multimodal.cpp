# Parakeet TDT 0.6B v3 speech-to-text

## Run it

Save a recording as `speech.wav` or download this sample.

```sh
curl -fsSL https://raw.githubusercontent.com/ggml-org/whisper.cpp/d2c6f05a46dacf663e357bcf0ed40f542a72825d/samples/jfk.wav -o speech.wav
```

Pull the model, then start [`multimodal serve`](../server.md) in another terminal for the HTTP examples.

```sh
multimodal pull parakeet
multimodal serve
```

### Transcription

Give Parakeet a recording of any length. It takes up to 60 seconds at once. The server cuts a longer recording at quiet moments into parts of at most 30 seconds, in which Parakeet misses fewer words, and returns one transcript.

```sh
multimodal run parakeet speech.wav
```

```sh
curl -fsS http://127.0.0.1:8000/v1/audio/transcriptions \
  -F model=parakeet -F file=@speech.wav \
  -F response_format=text
```

Parakeet can miss words in a recording that starts or ends in the middle of a sentence. If a second or more of sound has no words, it tries again with a little silence around the recording and keeps the more complete transcript. Such a recording takes two or three times as long.

### Language detection

Parakeet detects the spoken language from the recording. Save a Spanish recording as `spanish.wav` to transcribe it without a language setting.

```sh
multimodal run parakeet spanish.wav
```

```sh
curl -fsS http://127.0.0.1:8000/v1/audio/transcriptions \
  -F model=parakeet -F file=@spanish.wav \
  -F response_format=text
```

### Timestamps and subtitles

Linux CPU supports word offsets in verbose JSON. Save the transcript as `.srt` or `.vtt` for subtitles; long sentences are split into lines that fit on a screen. ROCm returns word offsets and one segment per utterance.

```sh
multimodal run parakeet speech.wav --set timestamps=word -o words.verbose_json
```

```sh
curl -fsS http://127.0.0.1:8000/v1/audio/transcriptions \
  -F model=parakeet -F file=@speech.wav \
  -F 'timestamp_granularities[]=word' -F response_format=verbose_json -o words.verbose_json
```

```sh
multimodal run parakeet speech.wav --set timestamps=segment -o speech.srt
```

```sh
curl -fsS http://127.0.0.1:8000/v1/audio/transcriptions \
  -F model=parakeet -F file=@speech.wav \
  -F 'timestamp_granularities[]=segment' -F response_format=srt -o speech.srt
```

## Precisions and memory

Available tags are `q8_0` (default), `f32`, `f16`, `q4_k` and, on CPU and on an iPhone (with Metal), `bf16`. BF16 takes about 1.4 to 1.8 times as long as `q8_0` on an x86-64 CPU and about 18 times as long on an ARM64 CPU, with no fewer word errors, so use `q8_0`. On an iPhone 17 Pro (a test app without Apple's increased memory limit, 3376 MiB per app), served requests after the first, for 9.5 to 24 s clips, took 0.07 to 0.29 s with `q8_0` and 0.1 to 1.2 s with `bf16`. `bf16` uses Metal on the iPhone because on the phone's CPU, tried in a test build, the same clips took 13 to 32 s, slower than real time. F32 uses an estimated 2.8 GB of system memory on CPU or 3.2–3.3 GB of device memory on CUDA. On ROCm it uses 2.9 GB for one user and up to 3.9 GB with many.

[Build from source](../build.md)
