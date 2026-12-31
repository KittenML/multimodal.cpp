# Qwen3-TTS text-to-speech

## Run it

Pull the model, then start [`multimodal serve`](../server.md) in another terminal for the HTTP examples.

```sh
multimodal pull qwen3-tts-custom
multimodal pull qwen3-tts-base
multimodal serve
```

### Preset voices

CustomVoice uses named voices such as `vivian` and `ryan`.

```sh
multimodal run qwen3-tts-custom 'Hello there.' --voice vivian -o speech.wav
```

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

```sh
multimodal run qwen3-tts-base 'Hello there.' --in ref_audio=reference.wav --in ref_text=reference.txt -o clone.wav
```

The HTTP examples use `jq`.

```sh
base64 < reference.wav | tr -d '\n' | jq -Rs --rawfile transcript reference.txt \
  '{"model":"qwen3-tts-base","input":"Hello there.","reference_text":$transcript,"response_format":"wav","reference_audio_b64":.}' |
  curl -fsS http://127.0.0.1:8000/v1/audio/speech \
    -H 'Content-Type: application/json' --data-binary @- -o clone.wav
```

### Cloning without a transcript

Base can use the voice embedding alone. This mode produced unusable speech in a CPU Q4 test.

```sh
multimodal run qwen3-tts-base 'Hello there.' --in ref_audio=reference.wav --set x_vector_only=true -o clone-no-transcript.wav
```

```sh
printf '{"model":"qwen3-tts-base","input":"Hello there.","control":{"x_vector_only_mode":true},"response_format":"wav","reference_audio_b64":"%s"}' \
  "$(base64 < reference.wav | tr -d '\n')" |
  curl -fsS http://127.0.0.1:8000/v1/audio/speech \
    -H 'Content-Type: application/json' --data-binary @- -o clone-no-transcript.wav
```

### Languages

Set a language code on either checkpoint, or use `auto`. CustomVoice French can skip words on Android.

```sh
multimodal run qwen3-tts-custom 'Hello there.' --voice ryan --language en -o speech.wav
```

```sh
curl -fsS http://127.0.0.1:8000/v1/audio/speech \
  -H 'Content-Type: application/json' \
  -d '{"model":"qwen3-tts-custom","input":"Hello there.","voice":"ryan","language":"en","response_format":"wav"}' \
  -o speech.wav
```

```sh
multimodal run qwen3-tts-base 'Hello there.' --in ref_audio=reference.wav --in ref_text=reference.txt --language en -o clone.wav
```

```sh
base64 < reference.wav | tr -d '\n' | jq -Rs --rawfile transcript reference.txt \
  '{"model":"qwen3-tts-base","input":"Hello there.","reference_text":$transcript,"language":"en","response_format":"wav","reference_audio_b64":.}' |
  curl -fsS http://127.0.0.1:8000/v1/audio/speech \
    -H 'Content-Type: application/json' --data-binary @- -o clone.wav
```

### Streaming

The native Linux and Windows CPU packs and the Windows NVIDIA pack can return raw 24 kHz PCM as they generate speech. Use the reference WAV and its `reference.txt` transcript for Base.

```sh
multimodal run qwen3-tts-custom 'Hello there. How are you today?' --voice ryan --stream -o speech.pcm
```

```sh
curl -fsSN http://127.0.0.1:8000/v1/audio/speech \
  -H 'Content-Type: application/json' \
  -d '{"model":"qwen3-tts-custom","input":"Hello there. How are you today?","voice":"ryan","stream":true,"response_format":"pcm"}' \
  -o speech.pcm
```

```sh
multimodal run qwen3-tts-base 'Hello there. How are you today?' --in ref_audio=reference.wav --in ref_text=reference.txt --stream -o clone.pcm
```

```sh
base64 < reference.wav | tr -d '\n' | jq -Rs --rawfile transcript reference.txt \
  '{"model":"qwen3-tts-base","input":"Hello there. How are you today?","reference_text":$transcript,"stream":true,"response_format":"pcm","reference_audio_b64":.}' |
  curl -fsSN http://127.0.0.1:8000/v1/audio/speech \
    -H 'Content-Type: application/json' --data-binary @- -o clone.pcm
```

### Sampling and seed

Set a sampling temperature and a seed for either checkpoint.

```sh
multimodal run qwen3-tts-custom 'Hello there.' --voice vivian --seed 7 --set temperature=0.7 -o speech.wav
```

```sh
curl -fsS http://127.0.0.1:8000/v1/audio/speech \
  -H 'Content-Type: application/json' \
  -d '{"model":"qwen3-tts-custom","input":"Hello there.","voice":"vivian","seed":7,"temperature":0.7,"response_format":"wav"}' \
  -o speech.wav
```

```sh
multimodal run qwen3-tts-base 'Hello there.' --in ref_audio=reference.wav --in ref_text=reference.txt --seed 7 --set temperature=0.7 -o clone.wav
```

```sh
base64 < reference.wav | tr -d '\n' | jq -Rs --rawfile transcript reference.txt \
  '{"model":"qwen3-tts-base","input":"Hello there.","reference_text":$transcript,"seed":7,"temperature":0.7,"response_format":"wav","reference_audio_b64":.}' |
  curl -fsS http://127.0.0.1:8000/v1/audio/speech \
    -H 'Content-Type: application/json' --data-binary @- -o clone.wav
```

### Weight precision

Select a precision with a model suffix on either checkpoint. Pull that precision before using it over HTTP.

```sh
multimodal run qwen3-tts-custom:f32 'Hello there.' --voice ryan -o speech.wav
```

```sh
curl -fsS http://127.0.0.1:8000/v1/audio/speech \
  -H 'Content-Type: application/json' \
  -d '{"model":"qwen3-tts-custom:f32","input":"Hello there.","voice":"ryan","response_format":"wav"}' \
  -o speech.wav
```

### Several requests at once

On NVIDIA GPUs under Linux and on AMD GPUs, `multimodal serve` speaks up to 8 requests at the same time and lets further ones wait (`q4_k`, and the 1.7B models on NVIDIA GPUs: one at a time). Send them in parallel; there is nothing to set (for the 0.6B models, `multimodal serve --set max_batch=4` takes fewer at once, down to 1). Each request beside the first takes about 0.3 GB more GPU memory, and more for a long text. Most of that memory is free again a few seconds after the last answer. When the card has no room for another request, that request waits for a running one to finish. If another program fills the card while requests are being spoken, the newest ones wait until there is room. A text that no longer fits on the card even alone fails, and the server stays up. NVIDIA cards need about 6.5 GB free for all 8, AMD cards about 8 GB, and about 10 GB with 1.7B Base in `f32`. NVIDIA GPUs under Windows, CPUs and Macs speak one request at a time.

The same seed gives the same audio only while no other request is spoken. Requests spoken together are computed in one batch, which changes the rounding and with it the sampled voice frames. To repeat an audio file exactly, send one request at a time.

## 1.7B Base

The 1.7B checkpoint clones voices like the 0.6B Base, with the same inputs and settings.

```sh
multimodal pull qwen3-tts-base-1.7b
multimodal run qwen3-tts-base-1.7b 'Hello there.' --in ref_audio=reference.wav --in ref_text=reference.txt -o clone.wav
```

## 1.7B VoiceDesign

VoiceDesign makes a new voice from a description. Without one it uses `A calm, warm female voice.` It takes no reference audio.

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

All models default to `q8_0`, which uses about 3.3 GB of memory for the 0.6B models and 1.7B Base, and 3.9 GB for 1.7B VoiceDesign. With 8 requests at once on an NVIDIA GPU under Linux, allow about 4.7 GB for 0.6B Base and 4.3 GB for 0.6B CustomVoice. Choose `f32`, `bf16`, `f16` or `q4_k` with a suffix such as `qwen3-tts-custom:q4_k`. The suffix selects the talker weights. The codec has its own precision. On x86-64 Linux and Windows CPUs, CustomVoice `bf16` keeps the talker at `bf16` and converts the code predictor to `q8_0` as it loads. `f16` is not offered on NVIDIA and AMD GPUs: some 0.6B requests did not stop speaking until the length limit, or gave no answer. Use `bf16`.

[Build from source](../build.md#development-builds).
