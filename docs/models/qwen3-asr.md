# Qwen3-ASR 0.6B speech-to-text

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

Give Qwen3-ASR a recording of any length. A long one is cut at quiet moments into parts of up to 60 seconds.

```sh
multimodal run qwen3-asr speech.wav
```

```sh
curl -fsS http://127.0.0.1:8000/v1/audio/transcriptions \
  -F model=qwen3-asr -F file=@speech.wav \
  -F response_format=text
```

For your microphone, use `multimodal listen qwen3-asr`.

### Languages

On Linux CPU, pass a language hint.

```sh
multimodal run qwen3-asr speech.wav --language en
```

```sh
curl -fsS http://127.0.0.1:8000/v1/audio/transcriptions \
  -F model=qwen3-asr -F file=@speech.wav \
  -F language=en -F response_format=text
```

### Prompting

Supply literal context, such as a name mentioned in the recording.

```sh
multimodal run qwen3-asr speech.wav --set prompt=Kennedy
```

```sh
curl -fsS http://127.0.0.1:8000/v1/audio/transcriptions \
  -F model=qwen3-asr -F file=@speech.wav \
  -F prompt=Kennedy -F response_format=text
```

## Precisions and memory

Choose a precision with a suffix, such as `qwen3-asr:f16`.

| Precision | Download | Memory on a CPU | On a GPU |
| --- | --- | --- | --- |
| `f32` | 3.1 GB | 3.4 GB | 4.1 to 4.4 GB |
| `f16` | 1.9 GB | 2.2 GB | 2.5 GB |
| `bf16` (CPU and iPhone) | 1.9 GB | 2.2 GB | |
| `q8_0` (default) | 0.8 GB | 1.2 GB | 2 GB |
| `q4_k` | 0.5 GB | 0.9 GB | 1.9 GB |

`bf16` is slower than `q8_0` and no more accurate. [Build from source](../build.md)
