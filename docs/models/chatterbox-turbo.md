# Chatterbox Turbo text-to-speech

## Run it

Pull the model, then start [`multimodal serve`](../server.md) in another terminal for the HTTP examples.

```sh
multimodal pull chatterbox-turbo
multimodal pull chatterbox-turbo-clone
multimodal serve
```

### Text to speech

The preset model reads English text in one voice, `default`.

```sh
multimodal run chatterbox-turbo 'Hello there.' -o speech.wav
```

```sh
curl -fsS http://127.0.0.1:8000/v1/audio/speech \
  -H 'Content-Type: application/json' \
  -d '{"model":"chatterbox-turbo","input":"Hello there.","response_format":"wav"}' \
  -o speech.wav
```

### Expression tags

Put a cue such as `[laugh]` in the English text. Both models accept it on a CPU.

```sh
multimodal run chatterbox-turbo '[laugh] Hello there.' -o speech.wav
```

```sh
curl -fsS http://127.0.0.1:8000/v1/audio/speech \
  -H 'Content-Type: application/json' \
  -d '{"model":"chatterbox-turbo","input":"[laugh] Hello there.","response_format":"wav"}' \
  -o speech.wav
```

### Voice cloning

Save 5 to 60 seconds of one person as a mono 16-bit WAV of 48 kHz or lower, `reference.wav`.

```sh
multimodal run chatterbox-turbo-clone 'Hello there.' --in ref_audio=reference.wav -o clone.wav
```

```sh
printf '{"model":"chatterbox-turbo-clone","input":"Hello there.","response_format":"wav","reference_audio_b64":"%s"}' \
  "$(base64 < reference.wav | tr -d '\n')" |
  curl -fsS http://127.0.0.1:8000/v1/audio/speech \
    -H 'Content-Type: application/json' --data-binary @- -o clone.wav
```

- Add `--seed 42` or `"seed":42` to repeat a clone, with the same device, precision and streaming mode.
- A request is at most 9 MiB.
- The recording is brought to the same loudness first. Send `"control":{"norm_loudness":false}` to skip that.
- It runs on CPUs, on NVIDIA GPUs and on an iPhone (`--device iphone`). On an iPhone, streaming, tags and the watermark are not checked.

### Streaming

The clone returns raw 24 kHz PCM by sentence.

```sh
multimodal run chatterbox-turbo-clone 'Hello there. How are you today?' --in ref_audio=reference.wav --stream -o clone.pcm
```

```sh
printf '{"model":"chatterbox-turbo-clone","input":"Hello there. How are you today?","stream":true,"response_format":"pcm","reference_audio_b64":"%s"}' \
  "$(base64 < reference.wav | tr -d '\n')" |
  curl -fsSN http://127.0.0.1:8000/v1/audio/speech \
    -H 'Content-Type: application/json' --data-binary @- -o clone.pcm
```

### Several requests at once

On NVIDIA GPUs under Linux, `multimodal serve` speaks up to 8 requests at the same time with the preset model in `f32`, `f16` or `q8_0`. A seed then no longer gives exactly the same sound. Clones, and the preset on Windows, are not batched.

### Watermark

Both models add a watermark to the sound.

## Precisions and memory

Both offer `f32`, `bf16`, `f16`, `q8_0` and `q4_k`. An iPhone has only `q8_0` and `q4_k` for the clone.

| Model | Default | Memory on a CPU | On an NVIDIA GPU |
| --- | --- | --- | --- |
| `chatterbox-turbo` | `q8_0` | about 1.1 GB | 3.8 GB |
| `chatterbox-turbo-clone` | `f32`; `q8_0` on ARM64 Linux and iPhone, `q4_k` on Android | 3.8 GB, or 2.3 GB with `q4_k` | 5.2 GB, or 4.1 GB with `q8_0` |

- A 4 GB phone runs the clone only with `q4_k`. A 6 GB phone also runs `q8_0`, `f16` and `bf16`, but not `f32`.
- On a 4 GB ARM64 board, keep the reference short.
- On a CPU, the higher precisions can be slower than real time, `bf16` most on a Mac or ARM64.
- On a smaller NVIDIA card under Linux, add `--device cpu`. Windows uses the CPU by itself when GPU memory is short, which is slower.

[Build from source](../build.md#development-builds).
