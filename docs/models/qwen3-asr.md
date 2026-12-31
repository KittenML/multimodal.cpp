# Qwen3-ASR 0.6B speech-to-text

Qwen3-ASR writes down what is said in a recording.

## Models

| Model | Precisions |
| --- | --- |
| `qwen3-asr` | `q8_0` (default), `f32`, `f16`, `q4_k`, and `bf16` on CPU and on an iPhone (with Metal) |

## Run it

Save a recording as `speech.wav` or download this sample.

```sh
curl -fsSL https://raw.githubusercontent.com/ggml-org/whisper.cpp/d2c6f05a46dacf663e357bcf0ed40f542a72825d/samples/jfk.wav -o speech.wav
```

Pull the model, then start [`multimodal serve`](../server.md) in another terminal for the HTTP examples.

```sh
multimodal pull qwen3-asr
multimodal serve
```

### Transcription

Give Qwen3-ASR a recording of any length. It hears 60 seconds at a time, so the server cuts a longer one at quiet moments and returns one transcript.

CLI:

```sh
multimodal run qwen3-asr speech.wav
```

HTTP:

```sh
curl -fsS http://127.0.0.1:8000/v1/audio/transcriptions \
  -F model=qwen3-asr -F file=@speech.wav \
  -F response_format=text
```

### Languages

On Linux CPU, pass a language hint to the GGUF checkpoint.

CLI:

```sh
multimodal run qwen3-asr speech.wav --language en
```

HTTP:

```sh
curl -fsS http://127.0.0.1:8000/v1/audio/transcriptions \
  -F model=qwen3-asr -F file=@speech.wav \
  -F language=en -F response_format=text
```

### Prompting

Supply literal context, such as a name mentioned in the recording.

CLI:

```sh
multimodal run qwen3-asr speech.wav --set prompt=Kennedy
```

HTTP:

```sh
curl -fsS http://127.0.0.1:8000/v1/audio/transcriptions \
  -F model=qwen3-asr -F file=@speech.wav \
  -F prompt=Kennedy -F response_format=text
```

## Precisions and memory

On a CPU, use `q8_0`: `bf16` is slower there with no fewer word errors.

| CPU | `bf16` time against `q8_0` |
| --- | --- |
| x86-64 | About 1.5 to 1.8 times as long |
| ARM64 | About 16 times as long |

| `f32` on | Memory |
| --- | --- |
| CPU | An estimated 3.7 GB of system memory |
| CUDA | 4.3–4.5 GB of device memory |
| ROCm | 3.8 GB for one user, up to 4.3 GB with many |

## Qwen3-ASR notes

On an iPhone 17 Pro (a test app without Apple's increased memory limit, 3376 MiB per app), served requests after the first, for 9.5 to 24 s clips, took:

| Precision | Time |
| --- | --- |
| `q8_0` | 0.5 to 1.2 s |
| `bf16` | 0.9 to 2.2 s |

`bf16` uses Metal on the iPhone because on the phone's CPU, tried in a test build, the same clips took 20 to 45 s, slower than real time.

[Build from source](../build.md)
