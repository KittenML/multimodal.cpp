# Chatterbox Turbo text-to-speech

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

Put a cue such as `[laugh]` in the English text. The preset and clone packs accept the cue on Linux x86-64 and Windows CPUs; the clone pack also on Linux ARM64 and Android. On a Mac's CPU both packs accept it too.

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

The clone pack runs on NVIDIA GPUs on Linux x86-64 and Windows (the default there, at `f32`), on Linux x86-64, Linux ARM64 and Windows CPUs, on an Apple silicon Mac's CPU, on Android, and on an iPhone with Metal at `q8_0` (the default there) and `q4_k`: add `--device iphone`. `f32`, `f16` and `bf16` ran out of memory on an iPhone 17 Pro, in a test app without Apple's increased memory limit (3,376 MiB), so they are not offered there. On an iPhone, streaming, expression tags and the watermark of the clone have not been checked. It uses the preset's Turbo weights plus a 528 MB GGUF with the voice, speech-token and speaker encoders. Save a mono PCM WAV longer than five seconds and up to sixty seconds as `reference.wav`, at 8 to 192 kHz. The recording is the only reference input. It is brought to -27 LUFS first; send `"control":{"norm_loudness":false}` to skip that. Requests are limited to 9 MiB, so save a long reference as 16-bit at 48 kHz or lower.

Android phones default to `q4_k`, the only precision that ran on a 4 GB phone (Galaxy A16), where it peaked at 1.9 GiB; `q8_0`, `f16` and `bf16` ran that phone out of memory. A 6 GB phone (Galaxy A53) also runs `q8_0`, `f16` and `bf16`, and not `f32`. On a Galaxy S25+ with 12 GB of memory the clone peaks at about 4.2 GiB in `f32` and 2.7 GiB in `q4_k`.

```sh
multimodal run chatterbox-turbo-clone 'Hello there.' --in ref_audio=reference.wav -o clone.wav
```

```sh
printf '{"model":"chatterbox-turbo-clone","input":"Hello there.","response_format":"wav","reference_audio_b64":"%s"}' \
  "$(base64 < reference.wav | tr -d '\n')" |
  curl -fsS http://127.0.0.1:8000/v1/audio/speech \
    -H 'Content-Type: application/json' --data-binary @- -o clone.wav
```

To repeat a clone, use `--seed 42` or `"seed":42` over HTTP. Keep the device, precision and streaming mode the same. Streaming increments the seed for each sentence. Zero can change the waveform, including when the seed wraps after 4294967295.

### Streaming

The clone returns watermarked PCM by sentence. Use the same reference WAV.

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

On NVIDIA GPUs under Linux, `multimodal serve` speaks up to 8 requests at the same time and lets further ones wait. Send them in parallel; there is nothing to set. It takes about 0.1 GB more GPU memory. This holds for `f32`, `f16` and `q8_0`. Short texts gain the most; texts of several sentences are still spoken almost one after the other. Voice cloning speaks one request at a time, and so does the preset under Windows.

For the preset, the same seed gives exactly the same audio only while no other request is spoken, because requests spoken together are computed in one batch, which changes the rounding.

### Watermark

The preset adds a watermark to the generated audio. The clone adds one too.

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

The preset defaults to `q8_0`, which takes up to 3.8 GB of device memory with CUDA on Linux and 3.1 GB on Windows. It also offers `f32`, `bf16`, `f16` and `q4_k`. On an x86-64 Linux CPU `q8_0` is faster than real time; the others take about 1.5 to 2.3 seconds per second of speech on a 6-core desktop processor. On an Apple M6 Mac's CPU a second of speech takes 0.3 s with `q8_0`, 1.0 to 1.4 s with `f16`, `q4_k` and `f32`, and 4.7 s with `bf16`. The CPU clone offers `f32`, `bf16`, `f16`, `q8_0` and `q4_k`; its encoders stay `f32`. It defaults to `f32`, on Linux ARM64 to `q8_0`, the highest precision that leaves a 4 GB machine room for the system, and on Android to `q4_k`. On the M6 Mac the clone takes 0.7 to 1.0 s per second of speech, and 3.0 s with `bf16`. With CUDA the clone takes about 5.2 GB of GPU memory at `f32` and 4.1 GB at `q8_0` on Linux; on a smaller card add `--device cpu`. On Windows it takes up to 5.8 and 4.7 GB, with a 55-second reference. Under Windows both use the CPU by themselves when the first GPU has less memory free than the model needs. An L4 under Windows takes about 0.4 seconds of work per second of audio, and the CPU of the same machine 2.5 to 3.4.

The clone on an 8-core ARM64 server with an 11 s reference. The long text is 1,900 characters, about 110 s of speech.

| Precision | Peak memory, short sentences | Peak memory, long text | Seconds of work per second of audio |
|---|---|---|---|
| `f32` | 4.8 GB | 4.8 GB | 1.05 |
| `bf16` | 3.9 GB | 3.9 GB | 5.6 |
| `f16` | 3.8 GB | 4.0 GB | 0.88 |
| `q8_0` (ARM64 default) | 3.4 GB | 3.6 GB | 0.91 |
| `q4_k` | 3.0 GB | 3.3 GB | 0.91 |

`f32` and `bf16` are slower than real time there. Under a memory limit without swap, `f32` stops on the long text at 4 GiB. `f16` runs it at 4 GiB with 0.2 GiB to spare, and stops at 3.5 GiB or with a 60 s reference. `q8_0` runs it at 3.5 GiB; with a 60 s reference it needs more than that, so on a 4 GB board keep the reference short.

On 8 cores of a Windows server (Xeon Platinum 8488C) with a 12 s reference, short sentences take 1.4 seconds of work per second of audio with `f32` and `bf16`, 1.3 with `f16` and 1.1 with `q8_0` and `q4_k`. The peak memory is 5.5 GB with `f32`, 3.8 GB with `bf16` and `f16`, 3.3 GB with `q8_0` and 3.0 GB with `q4_k`.

[Build from source](../build.md#development-builds).
