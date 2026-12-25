# Chatterbox Turbo

## Run it

Pull the model, then start [`multimodal serve`](../server.md) in another terminal for the HTTP examples.

```sh
multimodal pull chatterbox-turbo
multimodal pull chatterbox-turbo-clone
multimodal serve
```

### Text to speech

The preset model reads English text and returns a complete WAV.

```sh
multimodal run chatterbox-turbo 'Hello there.' -o speech.wav
```

```sh
curl -fsS http://127.0.0.1:8000/v1/audio/speech \
  -H 'Content-Type: application/json' \
  -d '{"model":"chatterbox-turbo","input":"Hello there.","response_format":"wav"}' \
  -o speech.wav
```

### Preset voice

Use `default` to select the included voice.

```sh
multimodal run chatterbox-turbo 'Hello there.' --voice default -o speech.wav
```

```sh
curl -fsS http://127.0.0.1:8000/v1/audio/speech \
  -H 'Content-Type: application/json' \
  -d '{"model":"chatterbox-turbo","input":"Hello there.","voice":"default","response_format":"wav"}' \
  -o speech.wav
```

### Expression tags

Put a cue such as `[laugh]` in the English text. The preset and clone packs accept the cue on the CPU, on Linux x86-64 and on a Mac.

```sh
multimodal run chatterbox-turbo '[laugh] Hello there.' --voice default -o speech.wav
```

```sh
curl -fsS http://127.0.0.1:8000/v1/audio/speech \
  -H 'Content-Type: application/json' \
  -d '{"model":"chatterbox-turbo","input":"[laugh] Hello there.","voice":"default","response_format":"wav"}' \
  -o speech.wav
```

### Voice cloning

The clone pack runs on the CPU, on Linux x86-64 and on a Mac. It uses the preset's Turbo weights plus a 528 MB GGUF with the voice, speech-token and speaker encoders. Save a mono PCM WAV longer than five seconds and up to sixty seconds as `reference.wav`, at 8 to 192 kHz. The recording is the only reference input. It is brought to -27 LUFS first; send `"control":{"norm_loudness":false}` to skip that. Requests are limited to 9 MiB, so save a long reference as 16-bit at 48 kHz or lower.

```sh
multimodal run chatterbox-turbo-clone 'Hello there.' --in ref_audio=reference.wav -o clone.wav
```

```sh
printf '{"model":"chatterbox-turbo-clone","input":"Hello there.","response_format":"wav","reference_audio_b64":"%s"}' \
  "$(base64 < reference.wav | tr -d '\n')" |
  curl -fsS http://127.0.0.1:8000/v1/audio/speech \
    -H 'Content-Type: application/json' --data-binary @- -o clone.wav
```

### Streaming

The CPU clone returns watermarked PCM by sentence. Use the same reference WAV.

```sh
multimodal run chatterbox-turbo-clone '[laugh] Hello there. How are you today?' --in ref_audio=reference.wav --stream -o clone.pcm
```

```sh
printf '{"model":"chatterbox-turbo-clone","input":"[laugh] Hello there. How are you today?","stream":true,"response_format":"pcm","reference_audio_b64":"%s"}' \
  "$(base64 < reference.wav | tr -d '\n')" |
  curl -fsSN http://127.0.0.1:8000/v1/audio/speech \
    -H 'Content-Type: application/json' --data-binary @- -o clone.pcm
```

### Several requests at once

On NVIDIA GPUs, `multimodal serve` speaks up to 8 requests at the same time and lets further ones wait. Send them in parallel; there is nothing to set. It takes about 0.1 GB more GPU memory. This holds for `f32`, `f16` and `q8_0`. Short texts gain the most; texts of several sentences are still spoken almost one after the other.

The same seed gives exactly the same audio only while no other request is spoken, because requests spoken together are computed in one batch, which changes the rounding.

### Watermark

The preset adds a watermark to the generated audio. The CPU clone adds one too.

```sh
multimodal run chatterbox-turbo 'Hello there.' -o watermarked.wav
```

```sh
curl -fsS http://127.0.0.1:8000/v1/audio/speech \
  -H 'Content-Type: application/json' \
  -d '{"model":"chatterbox-turbo","input":"Hello there.","response_format":"wav"}' \
  -o watermarked.wav
```

## Precisions and memory

The preset defaults to `q8_0`, which takes up to 3.8 GB of device memory with CUDA. It also offers `f32`, `bf16`, `f16` and `q4_k`. On a CPU under Linux x86-64 only `q8_0` runs. On a Mac's CPU all five run: on an Apple M6 a second of speech takes 0.3 s with `q8_0`, 1.0 to 1.4 s with `f16`, `q4_k` and `f32`, and 4.7 s with `bf16`. The CPU clone defaults to `f32` and also offers `bf16`, `f16`, `q8_0` and `q4_k`; its encoders stay `f32`. On the same Mac it takes 0.7 to 1.0 s per second of speech, and 3.0 s with `bf16`.

[Build from source](../build.md#development-builds).
