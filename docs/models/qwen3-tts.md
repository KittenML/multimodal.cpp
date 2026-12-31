# Qwen3-TTS text-to-speech

## Run it

Pull the model, then start [`multimodal serve`](../server.md) in another terminal for the HTTP examples.

```sh
multimodal pull qwen3-tts-custom
multimodal pull qwen3-tts-base
multimodal serve
```

The HTTP examples for cloning use `jq`.

### Preset voices

CustomVoice has the voices `ryan`, `vivian`, `serena`, `uncle_fu`, `dylan`, `eric`, `aiden`, `ono_anna` and `sohee`.

```sh
multimodal run qwen3-tts-custom 'Hello there.' --voice vivian -o speech.wav
```

```sh
curl -fsS http://127.0.0.1:8000/v1/audio/speech \
  -H 'Content-Type: application/json' \
  -d '{"model":"qwen3-tts-custom","input":"Hello there.","voice":"vivian","response_format":"wav"}' \
  -o speech.wav
```

### Voice cloning

Base clones a voice. Save a mono PCM WAV of up to 60 seconds as `reference.wav`, and its exact words as `reference.txt`.

```sh
multimodal run qwen3-tts-base 'Hello there.' --in ref_audio=reference.wav --in ref_text=reference.txt -o clone.wav
```

```sh
base64 < reference.wav | tr -d '\n' | jq -Rs --rawfile transcript reference.txt \
  '{"model":"qwen3-tts-base","input":"Hello there.","reference_text":$transcript,"response_format":"wav","reference_audio_b64":.}' |
  curl -fsS http://127.0.0.1:8000/v1/audio/speech \
    -H 'Content-Type: application/json' --data-binary @- -o clone.wav
```

Without the words, use `--set x_vector_only=true` in place of `ref_text`, or `"control":{"x_vector_only_mode":true}` over HTTP. The voice is then less close, and was unusable in a CPU test with `q4_k`.

### Streaming

Get raw 24 kHz PCM while it is made, on Linux and Windows CPUs and on NVIDIA GPUs under Windows.

```sh
multimodal run qwen3-tts-custom 'Hello there. How are you today?' --voice ryan --stream -o speech.pcm
```

```sh
curl -fsSN http://127.0.0.1:8000/v1/audio/speech \
  -H 'Content-Type: application/json' \
  -d '{"model":"qwen3-tts-custom","input":"Hello there. How are you today?","voice":"ryan","stream":true,"response_format":"pcm"}' \
  -o speech.pcm
```

A clone streams the same way.

### Settings

These work with every Qwen3-TTS model.

```sh
multimodal run qwen3-tts-custom 'Hello there.' --language en --seed 7 --set temperature=0.7 -o speech.wav
```

```sh
curl -fsS http://127.0.0.1:8000/v1/audio/speech \
  -H 'Content-Type: application/json' \
  -d '{"model":"qwen3-tts-custom","input":"Hello there.","language":"en","seed":7,"temperature":0.7,"response_format":"wav"}' \
  -o speech.wav
```

| Setting | What it does |
| --- | --- |
| `language` | A code such as `en`, or `auto` (the default) |
| `seed` | Repeats a result, as long as no other request is spoken at the same time |
| `temperature`, `top_k`, `top_p`, `repetition_penalty` | Sampling |
| `max_tokens` | Longest answer. 250 is 20 seconds. Set it if short sentences sometimes run on |

CustomVoice can skip French words on Android.

### Several requests at once

On NVIDIA GPUs under Linux and on AMD GPUs, `multimodal serve` speaks up to 8 requests at the same time (one at a time with `q4_k`, and with the 1.7B models on NVIDIA). Each one takes about 0.3 GB more memory, and more for a long text. All 8 need about 6.5 GB free on NVIDIA and 8 GB on AMD (10 GB with 1.7B Base in `f32`). Further requests wait, also while the card is full. A text too long for the card fails, and the server stays up. Windows with NVIDIA, CPUs and Macs do not batch. `multimodal serve --set max_batch=4` lowers the number for the 0.6B models.

## 1.7B Base

It clones voices like the 0.6B Base, with the same inputs and settings.

```sh
multimodal pull qwen3-tts-base-1.7b
multimodal run qwen3-tts-base-1.7b 'Hello there.' --in ref_audio=reference.wav --in ref_text=reference.txt -o clone.wav
```

## 1.7B VoiceDesign

VoiceDesign makes a new voice from a description, and takes no reference audio. Without one it uses `A calm, warm female voice.`

```sh
multimodal pull qwen3-tts-design-1.7b
multimodal run qwen3-tts-design-1.7b 'Hello there.' --instructions 'A calm, warm female voice.' -o design.wav
```

```sh
curl -fsS http://127.0.0.1:8000/v1/audio/speech \
  -H 'Content-Type: application/json' \
  -d '{"model":"qwen3-tts-design-1.7b","input":"Hello there.","instructions":"A calm, warm female voice.","response_format":"wav"}' \
  -o design.wav
```

Windows is not verified for the 1.7B models.

## Precisions and memory

All models default to `q8_0`. Choose `f32`, `bf16`, `f16` (CPU and Metal) or `q4_k` with a suffix, such as `qwen3-tts-custom:q4_k`. Pull it first to use it over HTTP.

| Memory | `q8_0` on a CPU | `q8_0` on a GPU | `f32` on a CPU | `f32` on a GPU |
| --- | --- | --- | --- | --- |
| `qwen3-tts-custom`, `qwen3-tts-base` | 2 GB | 3.5 to 4.7 GB | 4.5 GB | 4.6 to 6.1 GB |
| `qwen3-tts-base-1.7b` | 3.1 GB | 3.3 GB | 8.8 GB | 8 GB |
| `qwen3-tts-design-1.7b` | 2.9 GB | 3.9 GB | 8.6 GB | 7.8 GB |

On a Mac with Metal, the 1.7B models take about 5 GB with `q8_0` and 12 GB with `f32`.

[Build from source](../build.md#development-builds).
