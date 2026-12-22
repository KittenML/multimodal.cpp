# BreezeTTS 2

## Run it

Pull the model, then start [`multimodal serve`](../server.md) in another terminal for the HTTP examples.

```sh
multimodal pull breeze
multimodal serve
```

### Text to speech

Breeze reads a text prompt and returns 24 kHz audio.

```sh
multimodal run breeze 'Hello there.' -o speech.wav
```

```sh
curl -fsS http://127.0.0.1:8000/v1/audio/speech \
  -H 'Content-Type: application/json' \
  -d '{"model":"breeze","input":"Hello there.","response_format":"wav"}' \
  -o speech.wav
```

### Languages

The Linux CPU pack accepts English and Chinese in the same prompt.

```sh
multimodal run breeze '你好。 Hello there!' -o speech.wav
```

```sh
curl -fsS http://127.0.0.1:8000/v1/audio/speech \
  -H 'Content-Type: application/json' \
  -d '{"model":"breeze","input":"你好。 Hello there!","response_format":"wav"}' \
  -o speech.wav
```

### Vocal events

Put cues such as `(laugh)` in the prompt on Linux CPU.

```sh
multimodal run breeze 'Hello there! (laugh)' -o speech.wav
```

```sh
curl -fsS http://127.0.0.1:8000/v1/audio/speech \
  -H 'Content-Type: application/json' \
  -d '{"model":"breeze","input":"Hello there! (laugh)","response_format":"wav"}' \
  -o speech.wav
```

### Voice design

Describe the voice you want in plain language.

```sh
multimodal run breeze 'Hello there.' --instructions 'A soft, calm voice.' -o design.wav
```

```sh
curl -fsS http://127.0.0.1:8000/v1/audio/speech \
  -H 'Content-Type: application/json' \
  -d '{"model":"breeze","input":"Hello there.","control":{"instruct":"A soft, calm voice."},"response_format":"wav"}' \
  -o design.wav
```

### Voice cloning

Breeze uses a recording to reproduce the speaker’s voice. Save a mono PCM WAV up to 60 seconds long as `reference.wav` and save its exact words as `reference.txt`.

```sh
multimodal run breeze 'Hello there.' --in ref_audio=reference.wav --in ref_text=reference.txt -o clone.wav
```

The HTTP examples use `jq`.

```sh
base64 < reference.wav | tr -d '\n' | jq -Rs --rawfile transcript reference.txt \
  '{"model":"breeze","input":"Hello there.","reference_text":$transcript,"response_format":"wav","reference_audio_b64":.}' |
  curl -fsS http://127.0.0.1:8000/v1/audio/speech \
    -H 'Content-Type: application/json' --data-binary @- -o clone.wav
```

### Voice control

Add directions to a cloning request to change how the reference voice delivers the new text. Use the recording and transcript from Voice cloning.

```sh
multimodal run breeze 'Hello there.' --in ref_audio=reference.wav --in ref_text=reference.txt --instructions 'Speak softly.' -o soft.wav
```

```sh
base64 < reference.wav | tr -d '\n' | jq -Rs --rawfile transcript reference.txt \
  '{"model":"breeze","input":"Hello there.","reference_text":$transcript,"control":{"instruct":"Speak softly."},"response_format":"wav","reference_audio_b64":.}' |
  curl -fsS http://127.0.0.1:8000/v1/audio/speech \
    -H 'Content-Type: application/json' --data-binary @- -o soft.wav
```

## Precisions and memory

`q8_0` is the default. Choose `f32`, `bf16`, `f16` or `q4_k` with a suffix such as `breeze:q4_k`. On CPU, allow about 4.5 GB of host memory for `q8_0` or 3.9 GB for `q4_k`.

For live PCM on a standalone server, [build from source](../build.md#development-builds) with `MM_GGML_TTS_STREAMING=ON` and set `"streaming":true` in the model options.
