# BreezeTTS 2 text-to-speech

The weights, and the speech you make with them, are for research and non-commercial use only. See [Licences](../licences.md).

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

Save a mono PCM WAV of up to 60 seconds as `reference.wav`, and its exact words as `reference.txt`. The HTTP examples use `jq`.

```sh
multimodal run breeze 'Hello there.' --in ref_audio=reference.wav --in ref_text=reference.txt -o clone.wav
```

```sh
base64 < reference.wav | tr -d '\n' | jq -Rs --rawfile transcript reference.txt \
  '{"model":"breeze","input":"Hello there.","reference_text":$transcript,"response_format":"wav","reference_audio_b64":.}' |
  curl -fsS http://127.0.0.1:8000/v1/audio/speech \
    -H 'Content-Type: application/json' --data-binary @- -o clone.wav
```

### Voice control

Add directions to a cloning request to change how the voice speaks.

```sh
multimodal run breeze 'Hello there.' --in ref_audio=reference.wav --in ref_text=reference.txt --instructions 'Speak softly.' -o soft.wav
```

```sh
base64 < reference.wav | tr -d '\n' | jq -Rs --rawfile transcript reference.txt \
  '{"model":"breeze","input":"Hello there.","reference_text":$transcript,"control":{"instruct":"Speak softly."},"response_format":"wav","reference_audio_b64":.}' |
  curl -fsS http://127.0.0.1:8000/v1/audio/speech \
    -H 'Content-Type: application/json' --data-binary @- -o soft.wav
```

### Streaming

On Linux x86-64 with an NVIDIA GPU, get raw 24 kHz PCM over HTTP while Breeze generates it.

```sh
curl -fsSN http://127.0.0.1:8000/v1/audio/speech \
  -H 'Content-Type: application/json' \
  -d '{"model":"breeze","input":"Hello there. How are you today?","stream":true,"response_format":"pcm"}' \
  -o speech.pcm
```

### Settings

Set these with `--set name=value`, or under the same name in the HTTP request.

| Setting | What it does | Default |
| --- | --- | --- |
| `seed` | Repeats a result on the same device, 0 to 4294967295 | the model's own |
| `temperature`, `top_p`, `top_k`, `cfg_scale` | Sampling | the model's own |
| `max_tokens` | Longest speech for each piece of text, in frames of 80 ms, up to 16384. Raise it only if speech is cut off: it costs memory and time (at 16384, about 4 GB more main memory and 1.5 GB more GPU memory) | 1500, two minutes |
| `stream_frames_per_event` | Largest piece of a stream, in frames of 80 ms, 1 to 50. Only over HTTP, in `control` | 5 |

A request returns up to 10 minutes of audio, or 10 minutes for each part that `[pause:]` or `[voice:]` tags make.

Streamed audio is not sample-identical to the whole file and takes a little longer in total. Windows cannot stream Breeze yet.

## Precisions and memory

Choose a precision with a suffix, such as `breeze:q4_k`.

| Precision | Download | Memory on a CPU |
| --- | --- | --- |
| `f32` | 14.7 GB | 13.6 GB |
| `f16` | 9.4 GB | 8.9 GB |
| `bf16` | 7.3 GB | 8.2 GB. A GPU takes 6.4 to 6.8 GB |
| `q8_0` (default) | 5.1 GB | 6.2 GB |
| `q4_k` | 4.5 GB | 5.7 GB |

To stream on a Linux x86-64 CPU, [build from source](../build.md#development-builds) with `MM_GGML_TTS_STREAMING=ON` and set `"streaming":true` in the model options.
