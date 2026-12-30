# ZONOS3-Mini text-to-speech

## Run it

Pull the model, then start [`multimodal serve`](../server.md) in another terminal for the HTTP examples.

```sh
multimodal pull zonos3-mini
multimodal serve
```

### Text to speech

```sh
multimodal run zonos3-mini 'Hello there.' -o speech.wav
```

```sh
curl -fsS http://127.0.0.1:8000/v1/audio/speech \
  -H 'Content-Type: application/json' \
  -d '{"model":"zonos3-mini","input":"Hello there.","response_format":"wav"}' \
  -o speech.wav
```

The audio is 44.1 kHz mono. Text is read as written, so spell out numbers and abbreviations.

### Preset voices

The default voice is `Imogen`. The others are `Cillian`, `Jett`, `Morgana`, `Rupert`, `Sakura`, `Savannah`, `Thaddeus`, `Willow`, `Wyatt`, `Gaspard`, `Liesel`, `Wolfgang`, `Ananya`, `Arjun`, `Ginevra`, `Lorenzo`, `Minjun`, `Seoyeon`, `Haoran`, `Meilin`, `Leonor`, `Thiago`, `Rodrigo`, `Ximena`, `Chaitanya` and `Sravya`.

```sh
multimodal run zonos3-mini 'Hello there.' --voice Rupert -o speech.wav
```

```sh
curl -fsS http://127.0.0.1:8000/v1/audio/speech \
  -H 'Content-Type: application/json' \
  -d '{"model":"zonos3-mini","input":"Hello there.","voice":"Rupert","response_format":"wav"}' \
  -o speech.wav
```

### Voice cloning

Save a PCM WAV of the voice, at most 60 seconds long and at 8 to 192 kHz, as `reference.wav`. The file can be at most 6 MB: 60 seconds fit as 16-bit mono at up to 48 kHz, while a stereo or 96 kHz recording fits about 30 seconds. A few seconds of clear speech are enough; no transcript is needed.

```sh
multimodal run zonos3-mini 'Hello there.' --in ref_audio=reference.wav -o clone.wav
```

```sh
printf '{"model":"zonos3-mini","input":"Hello there.","response_format":"wav","reference_audio_b64":"%s"}' \
  "$(base64 < reference.wav | tr -d '\n')" |
  curl -fsS http://127.0.0.1:8000/v1/audio/speech \
    -H 'Content-Type: application/json' --data-binary @- -o clone.wav
```

### Sampling

```sh
multimodal run zonos3-mini 'Hello there.' --set temperature=0.6 --set top_p=0.8 --seed 1 -o speech.wav
```

```sh
curl -fsS http://127.0.0.1:8000/v1/audio/speech \
  -H 'Content-Type: application/json' \
  -d '{"model":"zonos3-mini","input":"Hello there.","temperature":0.6,"top_p":0.8,"seed":1,"response_format":"wav"}' \
  -o speech.wav
```

The settings and their defaults are `temperature` (0.75; 0 always takes the most likely sound), `top_k` (80, 0 is off), `top_p` (0.69), `min_p` (0, off), `repetition_penalty` (2.4) and `max_new_tokens` (2000, about two minutes of speech; a second of speech takes 15).
For longer speech, set `max_new_tokens` to a higher frame count. The prompt and generated frames share the model's context.

### Streaming

Audio arrives as 16-bit PCM while the model is still speaking.

```sh
multimodal run zonos3-mini 'Hello there. How are you today?' --stream -o speech.pcm
```

```sh
curl -fsSN http://127.0.0.1:8000/v1/audio/speech \
  -H 'Content-Type: application/json' \
  -d '{"model":"zonos3-mini","input":"Hello there. How are you today?","stream":true,"response_format":"pcm"}' \
  -o speech.pcm
```

### Several requests at once

On an NVIDIA or AMD GPU, `multimodal serve` speaks up to 64 requests at once and further ones wait. Each extra one adds about 35 MB of GPU memory the first time that many run together. On a CPU or a Mac it takes one request after another.

### Not supported yet

Text normalization, cloning from the raw reference recording (ZONOS3-Mini's `reference` speaker mode; cloning here uses the speaker embedding), speech editing, accents, pause markers and steering. One request holds about two minutes of speech; split longer texts. Only English has been checked, and only on Linux and macOS: the Windows, Android and iPhone builds have not been run.

## Precisions and memory

`q4_0` is the default: the publisher's post-training mix of 4-bit and 8-bit weights. `q8_0`, `f16`, `bf16` and `f32` are also offered.

```sh
multimodal run zonos3-mini:f16 'Hello there.' -o speech.wav
```

NVIDIA GPUs need compute capability 7.5 or newer (GeForce RTX 20 series and later, T4) on Linux and 8.9 or newer (RTX 40 series and later) on Windows. With an older GPU, such as a GTX 10 series card or a V100, the model runs on the CPU.

Peak memory, measured with short sentences:

| Precision | Download | CPU | GPU, one request | GPU, many requests |
|---|---|---|---|---|
| `q4_0` | 1.0 GB | 1.1 GB | 1.5 GB | 3.7 GB |
| `q8_0` | 1.4 GB | 1.5 GB | 1.9 GB | 4.0 GB |
| `f16` | 2.1 GB | 2.1 GB | 2.6 GB | 4.7 GB |
| `bf16` | 2.1 GB | 2.1 GB | 2.6 GB | 4.7 GB |
| `f32` | 3.9 GB | 3.8 GB | 4.2 GB | 6.3 GB |

[Build from source](../build.md#development-builds).
