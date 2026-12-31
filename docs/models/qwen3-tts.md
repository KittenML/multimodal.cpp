# Qwen3-TTS text-to-speech

Qwen3-TTS turns text into speech with a preset voice, a cloned voice or a voice made from a description.

## Models

| Model | Size | Voice |
| --- | --- | --- |
| `qwen3-tts-custom` | 0.6B | CustomVoice: [named voices](#preset-voices) |
| `qwen3-tts-base` | 0.6B | Base: [cloned](#voice-cloning) from a recording |
| `qwen3-tts-base-1.7b` | 1.7B | Base: [cloned](#17b-base) from a recording |
| `qwen3-tts-design-1.7b` | 1.7B | VoiceDesign: [made from a description](#17b-voicedesign) |

All default to `q8_0`. See [weight precision](#weight-precision). Windows is not verified for the 1.7B Base and VoiceDesign models, or for 1.7B CustomVoice on an NVIDIA GPU.

## Run it

Pull the model, then start [`multimodal serve`](../server.md) in another terminal for the HTTP examples.

```sh
multimodal pull qwen3-tts-custom
multimodal pull qwen3-tts-base
multimodal serve
```

### Preset voices

CustomVoice uses named voices such as `vivian` and `ryan`.

CLI:

```sh
multimodal run qwen3-tts-custom 'Hello there.' --voice vivian -o speech.wav
```

HTTP:

```sh
curl -fsS http://127.0.0.1:8000/v1/audio/speech \
  -H 'Content-Type: application/json' \
  -d '{"model":"qwen3-tts-custom","input":"Hello there.","voice":"vivian","response_format":"wav"}' \
  -o speech.wav
```

CustomVoice and Base split a long text, where possible at the end of a sentence, and speak the parts in the same voice. VoiceDesign speaks a text in one piece, about two and a half minutes of speech at most, and gives an error for a longer one.

CustomVoice sometimes keeps speaking after a short sentence (2 of 63 at `q8_0` on a Windows CPU). To stop it with an error, add `--set max_tokens=750`, or `"control":{"max_tokens":750}` over HTTP. The limit is for each part of a long text; 750 is one minute of speech.

### Voice cloning

Base clones a voice from a reference recording. Save a mono PCM WAV up to 60 seconds long as `reference.wav` and save its exact words as `reference.txt`.

CLI:

```sh
multimodal run qwen3-tts-base 'Hello there.' --in ref_audio=reference.wav --in ref_text=reference.txt -o clone.wav
```

HTTP (these examples use `jq`):

```sh
base64 < reference.wav | tr -d '\n' | jq -Rs --rawfile transcript reference.txt \
  '{"model":"qwen3-tts-base","input":"Hello there.","reference_text":$transcript,"response_format":"wav","reference_audio_b64":.}' |
  curl -fsS http://127.0.0.1:8000/v1/audio/speech \
    -H 'Content-Type: application/json' --data-binary @- -o clone.wav
```

### Cloning without a transcript

Base can use the voice embedding alone. This mode produced unusable speech in a CPU Q4 test.

CLI:

```sh
multimodal run qwen3-tts-base 'Hello there.' --in ref_audio=reference.wav --set x_vector_only=true -o clone-no-transcript.wav
```

HTTP:

```sh
printf '{"model":"qwen3-tts-base","input":"Hello there.","control":{"x_vector_only_mode":true},"response_format":"wav","reference_audio_b64":"%s"}' \
  "$(base64 < reference.wav | tr -d '\n')" |
  curl -fsS http://127.0.0.1:8000/v1/audio/speech \
    -H 'Content-Type: application/json' --data-binary @- -o clone-no-transcript.wav
```

### Languages

Set a language code on either checkpoint, or use `auto`. CustomVoice French can skip words on Android.

CustomVoice:

CLI:

```sh
multimodal run qwen3-tts-custom 'Hello there.' --voice ryan --language en -o speech.wav
```

HTTP:

```sh
curl -fsS http://127.0.0.1:8000/v1/audio/speech \
  -H 'Content-Type: application/json' \
  -d '{"model":"qwen3-tts-custom","input":"Hello there.","voice":"ryan","language":"en","response_format":"wav"}' \
  -o speech.wav
```

Base:

CLI:

```sh
multimodal run qwen3-tts-base 'Hello there.' --in ref_audio=reference.wav --in ref_text=reference.txt --language en -o clone.wav
```

HTTP:

```sh
base64 < reference.wav | tr -d '\n' | jq -Rs --rawfile transcript reference.txt \
  '{"model":"qwen3-tts-base","input":"Hello there.","reference_text":$transcript,"language":"en","response_format":"wav","reference_audio_b64":.}' |
  curl -fsS http://127.0.0.1:8000/v1/audio/speech \
    -H 'Content-Type: application/json' --data-binary @- -o clone.wav
```

### Streaming

These packs can return raw 24 kHz PCM as they generate speech:

- native Linux and Windows CPU packs
- the Windows NVIDIA pack

Use the reference WAV and its `reference.txt` transcript for Base.

CustomVoice:

CLI:

```sh
multimodal run qwen3-tts-custom 'Hello there. How are you today?' --voice ryan --stream -o speech.pcm
```

HTTP:

```sh
curl -fsSN http://127.0.0.1:8000/v1/audio/speech \
  -H 'Content-Type: application/json' \
  -d '{"model":"qwen3-tts-custom","input":"Hello there. How are you today?","voice":"ryan","stream":true,"response_format":"pcm"}' \
  -o speech.pcm
```

Base:

CLI:

```sh
multimodal run qwen3-tts-base 'Hello there. How are you today?' --in ref_audio=reference.wav --in ref_text=reference.txt --stream -o clone.pcm
```

HTTP:

```sh
base64 < reference.wav | tr -d '\n' | jq -Rs --rawfile transcript reference.txt \
  '{"model":"qwen3-tts-base","input":"Hello there. How are you today?","reference_text":$transcript,"stream":true,"response_format":"pcm","reference_audio_b64":.}' |
  curl -fsSN http://127.0.0.1:8000/v1/audio/speech \
    -H 'Content-Type: application/json' --data-binary @- -o clone.pcm
```

### Sampling and seed

Set a sampling temperature and a seed for either checkpoint.

CustomVoice:

CLI:

```sh
multimodal run qwen3-tts-custom 'Hello there.' --voice vivian --seed 7 --set temperature=0.7 -o speech.wav
```

HTTP:

```sh
curl -fsS http://127.0.0.1:8000/v1/audio/speech \
  -H 'Content-Type: application/json' \
  -d '{"model":"qwen3-tts-custom","input":"Hello there.","voice":"vivian","seed":7,"temperature":0.7,"response_format":"wav"}' \
  -o speech.wav
```

Base:

CLI:

```sh
multimodal run qwen3-tts-base 'Hello there.' --in ref_audio=reference.wav --in ref_text=reference.txt --seed 7 --set temperature=0.7 -o clone.wav
```

HTTP:

```sh
base64 < reference.wav | tr -d '\n' | jq -Rs --rawfile transcript reference.txt \
  '{"model":"qwen3-tts-base","input":"Hello there.","reference_text":$transcript,"seed":7,"temperature":0.7,"response_format":"wav","reference_audio_b64":.}' |
  curl -fsS http://127.0.0.1:8000/v1/audio/speech \
    -H 'Content-Type: application/json' --data-binary @- -o clone.wav
```

### Weight precision

Select a precision with a model suffix such as `qwen3-tts-custom:q4_k`. Pull that precision before using it over HTTP.

CLI:

```sh
multimodal run qwen3-tts-custom:f32 'Hello there.' --voice ryan -o speech.wav
```

HTTP:

```sh
curl -fsS http://127.0.0.1:8000/v1/audio/speech \
  -H 'Content-Type: application/json' \
  -d '{"model":"qwen3-tts-custom:f32","input":"Hello there.","voice":"ryan","response_format":"wav"}' \
  -o speech.wav
```

- Choose `f32`, `bf16`, `f16` or `q4_k` instead of the default `q8_0`.
- The suffix selects the talker weights. The codec has its own precision.
- On x86-64 Linux and Windows CPUs, CustomVoice `bf16` keeps the talker at `bf16`. It converts the code predictor to `q8_0` as it loads.
- `f16` is not offered on NVIDIA and AMD GPUs: some 0.6B requests did not stop speaking until the length limit, or gave no answer. Use `bf16`.

### Several requests at once

| `multimodal serve` on | Requests at once |
| --- | --- |
| NVIDIA GPUs under Linux, and AMD GPUs | Up to 8, further ones wait |
| The same GPUs with `q4_k` | 1 |
| 1.7B models on NVIDIA GPUs | 1 |
| NVIDIA GPUs under Windows, CPUs and Macs | 1 |

- Send requests in parallel. There is nothing to set.
- For the 0.6B models, `multimodal serve --set max_batch=4` takes fewer at once, down to 1.
- Each request beside the first takes about 0.3 GB more GPU memory, and more for a long text.
- Most of that memory is free again a few seconds after the last answer.
- When the card has no room for another request, it waits for a running one to finish.
- If another program fills the card while requests are being spoken, the newest ones wait until there is room.
- A text that no longer fits on the card even alone fails, and the server stays up.

| Card | GPU memory free for all 8 |
| --- | --- |
| NVIDIA | About 6.5 GB |
| AMD | About 8 GB |
| AMD with 1.7B Base in `f32` | About 10 GB |

The same seed gives the same audio only while no other request is spoken. Requests spoken together are computed in one batch, which changes the rounding and with it the sampled voice frames. To repeat an audio file exactly, send one request at a time.

## 1.7B Base

The 1.7B checkpoint clones voices like the 0.6B Base, with the same inputs and settings.

```sh
multimodal pull qwen3-tts-base-1.7b
multimodal run qwen3-tts-base-1.7b 'Hello there.' --in ref_audio=reference.wav --in ref_text=reference.txt -o clone.wav
```

## 1.7B CustomVoice

The 1.7B checkpoint has the same voices as the 0.6B CustomVoice and also follows a style instruction. Windows, macOS and iPhone are not verified for it.

```sh
multimodal pull qwen3-tts-custom-1.7b
multimodal run qwen3-tts-custom-1.7b 'Hello there.' --voice vivian --instructions 'Speak slowly and sadly.' -o speech.wav
```

```sh
curl -fsS http://127.0.0.1:8000/v1/audio/speech \
  -H 'Content-Type: application/json' \
  -d '{"model":"qwen3-tts-custom-1.7b","input":"Hello there.","voice":"vivian","instructions":"Speak slowly and sadly.","response_format":"wav"}' \
  -o speech.wav
```

## 1.7B VoiceDesign

VoiceDesign makes a new voice from a description. Without one it uses `A calm, warm female voice.` It takes no reference audio.

```sh
multimodal pull qwen3-tts-design-1.7b
multimodal run qwen3-tts-design-1.7b 'Hello there.' --instructions 'A calm, warm female voice.' -o design.wav
```

HTTP:

```sh
curl -fsS http://127.0.0.1:8000/v1/audio/speech \
  -H 'Content-Type: application/json' \
  -d '{"model":"qwen3-tts-design-1.7b","input":"Hello there.","instructions":"A calm, warm female voice.","response_format":"wav"}' \
  -o design.wav
```

## Precisions and memory

| Model | Memory at `q8_0` (default) |
| --- | --- |
| 0.6B models and 1.7B Base | About 3.3 GB |
| 1.7B VoiceDesign | 3.9 GB |
| 1.7B CustomVoice | 4.1 GB |

With 8 requests at once on an NVIDIA GPU under Linux:

| Model | Allow about |
| --- | --- |
| 0.6B Base | 4.7 GB |
| 0.6B CustomVoice | 4.3 GB |

[Build from source](../build.md#development-builds).
