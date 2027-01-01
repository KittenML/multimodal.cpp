# Parakeet TDT 0.6B v3 speech-to-text

Parakeet writes down what is said in a recording. [Parakeet Ultra](#parakeet-ultra) is Moondream's version of it.

## Models

| Model | Precisions |
| --- | --- |
| `parakeet` | `q8_0` (default), `f32`, `f16`, `q4_k`, and `bf16` on CPU and on an iPhone (with Metal) |
| `parakeet-ultra` | The same |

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

CLI:

```sh
multimodal run parakeet speech.wav
```

HTTP:

```sh
curl -fsS http://127.0.0.1:8000/v1/audio/transcriptions \
  -F model=parakeet -F file=@speech.wav \
  -F response_format=text
```

Parakeet can miss words in a recording that starts or ends in the middle of a sentence. If a second or more of sound has no words, it tries again with a little silence around the recording and keeps the more complete transcript. Such a recording takes two or three times as long.

### Language detection

Parakeet detects the spoken language from the recording. Save a Spanish recording as `spanish.wav` to transcribe it without a language setting.

CLI:

```sh
multimodal run parakeet spanish.wav
```

HTTP:

```sh
curl -fsS http://127.0.0.1:8000/v1/audio/transcriptions \
  -F model=parakeet -F file=@spanish.wav \
  -F response_format=text
```

### Timestamps and subtitles

Save the transcript as `.srt` or `.vtt` for subtitles. Long sentences are split into lines that fit on a screen.

| Backend | Offsets |
| --- | --- |
| Linux CPU | Word offsets in verbose JSON |
| ROCm | Word offsets and one segment per utterance |

CLI:

```sh
multimodal run parakeet speech.wav --set timestamps=word -o words.verbose_json
```

HTTP:

```sh
curl -fsS http://127.0.0.1:8000/v1/audio/transcriptions \
  -F model=parakeet -F file=@speech.wav \
  -F 'timestamp_granularities[]=word' -F response_format=verbose_json -o words.verbose_json
```

CLI:

```sh
multimodal run parakeet speech.wav --set timestamps=segment -o speech.srt
```

HTTP:

```sh
curl -fsS http://127.0.0.1:8000/v1/audio/transcriptions \
  -F model=parakeet -F file=@speech.wav \
  -F 'timestamp_granularities[]=segment' -F response_format=srt -o speech.srt
```

## Parakeet Ultra

[Parakeet Ultra](https://huggingface.co/moondream/parakeet-ultra) is Moondream's further training of Parakeet TDT 0.6B v3 (CC BY 4.0). It has the same size and languages, and everything above works the same way: put `parakeet-ultra` where the commands say `parakeet`.

CLI:

```sh
multimodal pull parakeet-ultra
multimodal run parakeet-ultra speech.wav
```

HTTP:

```sh
curl -fsS http://127.0.0.1:8000/v1/audio/transcriptions \
  -F model=parakeet-ultra -F file=@speech.wav \
  -F response_format=text
```

[Parakeet Ultra benchmarks](../benchmarks/parakeet-ultra.md)

## Precisions and memory

For Parakeet TDT 0.6B v3 on a CPU, use `q8_0`: `bf16` is slower there with no fewer word errors.

| CPU | `bf16` time against `q8_0` |
| --- | --- |
| x86-64 | About 1.4 to 1.8 times as long |
| ARM64 | About 18 times as long |

| `f32` on | Memory |
| --- | --- |
| CPU | An estimated 2.8 GB of system memory |
| CUDA | 3.2–3.3 GB of device memory |
| ROCm | 2.9 GB for one user, up to 3.9 GB with many |

## Parakeet notes

On an iPhone 17 Pro (a test app without Apple's increased memory limit, 3376 MiB per app), served requests after the first, for 9.5 to 24 s clips, took:

| Precision | Time |
| --- | --- |
| `q8_0` | 0.07 to 0.29 s |
| `bf16` | 0.1 to 1.2 s |

`bf16` uses Metal on the iPhone because on the phone's CPU, tried in a test build, the same clips took 13 to 32 s, slower than real time.

[Build from source](../build.md)
