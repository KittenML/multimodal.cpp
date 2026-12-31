# BreezeTTS 2 text-to-speech

BreezeTTS 2 turns text into speech. It can also design a voice from a description or clone one from a recording.

## Models

| Model | Precisions |
| --- | --- |
| `breeze` | `q8_0` (default), `f32`, `bf16`, `f16`, `q4_k` |

Choose a precision with a suffix such as `breeze:q4_k`.

## Run it

Pull the model, then start [`multimodal serve`](../server.md) in another terminal for the HTTP examples.

```sh
multimodal pull breeze
multimodal serve
```

### Text to speech

Breeze reads a text prompt and returns 24 kHz audio.

CLI:

```sh
multimodal run breeze 'Hello there.' -o speech.wav
```

HTTP:

```sh
curl -fsS http://127.0.0.1:8000/v1/audio/speech \
  -H 'Content-Type: application/json' \
  -d '{"model":"breeze","input":"Hello there.","response_format":"wav"}' \
  -o speech.wav
```

A request returns at most 10 minutes of audio, or 10 minutes for each part when `[pause:]` or `[voice:]` tags split it.

### Languages

The Linux CPU pack accepts English and Chinese in the same prompt.

CLI:

```sh
multimodal run breeze '你好。 Hello there!' -o speech.wav
```

HTTP:

```sh
curl -fsS http://127.0.0.1:8000/v1/audio/speech \
  -H 'Content-Type: application/json' \
  -d '{"model":"breeze","input":"你好。 Hello there!","response_format":"wav"}' \
  -o speech.wav
```

### Vocal events

Put cues such as `(laugh)` in the prompt on Linux CPU.

CLI:

```sh
multimodal run breeze 'Hello there! (laugh)' -o speech.wav
```

HTTP:

```sh
curl -fsS http://127.0.0.1:8000/v1/audio/speech \
  -H 'Content-Type: application/json' \
  -d '{"model":"breeze","input":"Hello there! (laugh)","response_format":"wav"}' \
  -o speech.wav
```

### Voice design

Describe the voice you want in plain language.

CLI:

```sh
multimodal run breeze 'Hello there.' --instructions 'A soft, calm voice.' -o design.wav
```

HTTP:

```sh
curl -fsS http://127.0.0.1:8000/v1/audio/speech \
  -H 'Content-Type: application/json' \
  -d '{"model":"breeze","input":"Hello there.","control":{"instruct":"A soft, calm voice."},"response_format":"wav"}' \
  -o design.wav
```

### Voice cloning

Breeze uses a recording to reproduce the speaker’s voice. Save a mono PCM WAV up to 60 seconds long as `reference.wav` and save its exact words as `reference.txt`.

CLI:

```sh
multimodal run breeze 'Hello there.' --in ref_audio=reference.wav --in ref_text=reference.txt -o clone.wav
```

HTTP (these examples use `jq`):

```sh
base64 < reference.wav | tr -d '\n' | jq -Rs --rawfile transcript reference.txt \
  '{"model":"breeze","input":"Hello there.","reference_text":$transcript,"response_format":"wav","reference_audio_b64":.}' |
  curl -fsS http://127.0.0.1:8000/v1/audio/speech \
    -H 'Content-Type: application/json' --data-binary @- -o clone.wav
```

### Voice control

Add directions to a cloning request to change how the reference voice delivers the new text. Use the recording and transcript from Voice cloning.

CLI:

```sh
multimodal run breeze 'Hello there.' --in ref_audio=reference.wav --in ref_text=reference.txt --instructions 'Speak softly.' -o soft.wav
```

HTTP:

```sh
base64 < reference.wav | tr -d '\n' | jq -Rs --rawfile transcript reference.txt \
  '{"model":"breeze","input":"Hello there.","reference_text":$transcript,"control":{"instruct":"Speak softly."},"response_format":"wav","reference_audio_b64":.}' |
  curl -fsS http://127.0.0.1:8000/v1/audio/speech \
    -H 'Content-Type: application/json' --data-binary @- -o soft.wav
```

### Streaming

On Linux x86-64 with an NVIDIA GPU, `POST /v1/audio/speech` with `"stream":true` and `"response_format":"pcm"` sends 24 kHz PCM while Breeze generates it.

- Streamed audio speaks the same text but is not sample-identical to buffered audio.
- A streamed request takes a few percent longer in total.
- `"control":{"stream_frames_per_event":N}` sets the largest chunk, in 80 ms frames: 5 by default, at most 50.

On a Linux x86-64 CPU, [build from source](../build.md#development-builds) with `MM_GGML_TTS_STREAMING=ON` and set `"streaming":true` in the model options. Windows builds cannot stream Breeze yet.

## Precisions and memory

`q8_0` is the default. On CPU, allow about:

| Precision | Host memory |
| --- | --- |
| `q8_0` | 6.2 GB |
| `q4_k` | 5.7 GB |

## Breeze notes

`max_tokens` limits the audio of each text chunk, in 80 ms frames: 1500 (two minutes) by default, at most 16384. A high value costs memory and time even for a short sentence, so raise it only if speech is cut off. At 16384, on an RTX 4090:

| Cost at 16384 | Amount |
| --- | --- |
| Host memory | About 4 GB more |
| GPU memory | 1.5 GB more |
| Time | 4 s instead of 1 s |
| With `cfg_scale` | Twice the memory |
