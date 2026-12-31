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

Give Parakeet a recording of any length. It detects the spoken language. A long one is cut at quiet moments into parts of up to 30 seconds. Where sound gets no words, a part is tried again, which takes two or three times as long.

```sh
multimodal run parakeet speech.wav
```

```sh
curl -fsS http://127.0.0.1:8000/v1/audio/transcriptions \
  -F model=parakeet -F file=@speech.wav \
  -F response_format=text
```

For your microphone, use `multimodal listen parakeet`.

### Timestamps and subtitles

Write SRT subtitles. Use `.vtt` and `response_format=vtt` for WebVTT.

```sh
multimodal run parakeet speech.wav -o speech.srt
```

```sh
curl -fsS http://127.0.0.1:8000/v1/audio/transcriptions \
  -F model=parakeet -F file=@speech.wav \
  -F response_format=srt -o speech.srt
```

On a Linux CPU and on ROCm, you can also get the start and end of each word in verbose JSON.

```sh
multimodal run parakeet speech.wav --set timestamps=word -o words.verbose_json
```

```sh
curl -fsS http://127.0.0.1:8000/v1/audio/transcriptions \
  -F model=parakeet -F file=@speech.wav \
  -F 'timestamp_granularities[]=word' -F response_format=verbose_json -o words.verbose_json
```

To put speakers on the transcript, see [Who said what](../cli.md#who-said-what).

## Precisions and memory

Choose a precision with a suffix, such as `parakeet:f16`.

| Precision | Download | Memory on a CPU | On a GPU |
| --- | --- | --- | --- |
| `f32` | 2.5 GB | 2.6 GB | 3.1 to 3.9 GB |
| `f16` | 1.3 GB | 1.4 GB | 1.9 to 2.5 GB |
| `bf16` (CPU and iPhone) | 1.3 GB | 1.5 GB | |
| `q8_0` (default) | 0.7 GB | 0.9 GB | 1.4 to 2 GB |
| `q4_k` | 0.4 GB | 0.6 GB | 1.1 to 1.7 GB |

`bf16` is slower than `q8_0` and no more accurate. [Build from source](../build.md)
