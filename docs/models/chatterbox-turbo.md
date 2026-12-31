# Chatterbox Turbo text-to-speech

Chatterbox Turbo turns English text into speech.

## Models

| Model | Voice | Precisions |
| --- | --- | --- |
| `chatterbox-turbo` | Preset | `q8_0` (default), `f32`, `bf16`, `f16`, `q4_k` |
| `chatterbox-turbo-clone` | [Cloned](#voice-cloning) from a recording | See [Precisions and memory](#precisions-and-memory) |

## Run it

Pull the model, then start [`multimodal serve`](../server.md) in another terminal for the HTTP examples.

```sh
multimodal pull chatterbox-turbo
multimodal pull chatterbox-turbo-clone
multimodal serve
```

### Text to speech

The preset model reads English text and returns a complete WAV.

CLI:

```sh
multimodal run chatterbox-turbo 'Hello there.' -o speech.wav
```

HTTP:

```sh
curl -fsS http://127.0.0.1:8000/v1/audio/speech \
  -H 'Content-Type: application/json' \
  -d '{"model":"chatterbox-turbo","input":"Hello there.","response_format":"wav"}' \
  -o speech.wav
```

### Preset voice

Use `default` to select the included voice.

CLI:

```sh
multimodal run chatterbox-turbo 'Hello there.' --voice default -o speech.wav
```

HTTP:

```sh
curl -fsS http://127.0.0.1:8000/v1/audio/speech \
  -H 'Content-Type: application/json' \
  -d '{"model":"chatterbox-turbo","input":"Hello there.","voice":"default","response_format":"wav"}' \
  -o speech.wav
```

### Expression tags

Put a cue such as `[laugh]` in the English text.

| Platform | Packs that accept the cue |
| --- | --- |
| Linux x86-64 and Windows CPUs | Preset and clone |
| Linux ARM64 and Android | Clone |
| Mac CPU | Preset and clone |

CLI:

```sh
multimodal run chatterbox-turbo '[laugh] Hello there.' --voice default -o speech.wav
```

HTTP:

```sh
curl -fsS http://127.0.0.1:8000/v1/audio/speech \
  -H 'Content-Type: application/json' \
  -d '{"model":"chatterbox-turbo","input":"[laugh] Hello there.","voice":"default","response_format":"wav"}' \
  -o speech.wav
```

### Voice cloning

| The clone pack runs on | Notes |
| --- | --- |
| NVIDIA GPUs on Linux x86-64 and Windows | The default there, at `f32` |
| Linux x86-64, Linux ARM64 and Windows CPUs | |
| Apple silicon Mac CPU | |
| Android | |
| iPhone with Metal | `q8_0` (the default there) and `q4_k`: add `--device iphone` |

On an iPhone:

- `f32`, `f16` and `bf16` ran out of memory on an iPhone 17 Pro, so they are not offered there. That was in a test app without Apple's increased memory limit (3,376 MiB).
- Streaming, expression tags and the watermark of the clone have not been checked.

The clone uses the preset's Turbo weights plus a 528 MB GGUF with the voice, speech-token and speaker encoders.

Reference audio:

- Save a mono PCM WAV longer than five seconds and up to sixty seconds as `reference.wav`, at 8 to 192 kHz.
- The recording is the only reference input.
- It is brought to -27 LUFS first. Send `"control":{"norm_loudness":false}` to skip that.
- Requests are limited to 9 MiB, so save a long reference as 16-bit at 48 kHz or lower.

On Android phones:

- The default is `q4_k`, the only precision that ran on a 4 GB phone (Galaxy A16). It peaked at 1.9 GiB there. `q8_0`, `f16` and `bf16` ran that phone out of memory.
- A 6 GB phone (Galaxy A53) also runs `q8_0`, `f16` and `bf16`, and not `f32`.
- On a Galaxy S25+ with 12 GB of memory the clone peaks at about 4.2 GiB in `f32` and 2.7 GiB in `q4_k`.

CLI:

```sh
multimodal run chatterbox-turbo-clone 'Hello there.' --in ref_audio=reference.wav -o clone.wav
```

HTTP:

```sh
printf '{"model":"chatterbox-turbo-clone","input":"Hello there.","response_format":"wav","reference_audio_b64":"%s"}' \
  "$(base64 < reference.wav | tr -d '\n')" |
  curl -fsS http://127.0.0.1:8000/v1/audio/speech \
    -H 'Content-Type: application/json' --data-binary @- -o clone.wav
```

To repeat a clone, use `--seed 42` or `"seed":42` over HTTP.

- Keep the device, precision and streaming mode the same.
- Streaming increments the seed for each sentence.
- Zero can change the waveform, including when the seed wraps after 4294967295.

### Streaming

The clone returns watermarked PCM by sentence. Use the same reference WAV.

CLI:

```sh
multimodal run chatterbox-turbo-clone '[laugh] Hello there. How are you today?' --in ref_audio=reference.wav --stream -o clone.pcm
```

HTTP:

```sh
printf '{"model":"chatterbox-turbo-clone","input":"[laugh] Hello there. How are you today?","stream":true,"response_format":"pcm","reference_audio_b64":"%s"}' \
  "$(base64 < reference.wav | tr -d '\n')" |
  curl -fsSN http://127.0.0.1:8000/v1/audio/speech \
    -H 'Content-Type: application/json' --data-binary @- -o clone.pcm
```

### Several requests at once

On NVIDIA GPUs under Linux, `multimodal serve` speaks up to 8 requests at the same time and lets further ones wait.

- Send them in parallel. There is nothing to set.
- It takes about 0.1 GB more GPU memory.
- This holds for `f32`, `f16` and `q8_0`.
- Short texts gain the most. Texts of several sentences are still spoken almost one after the other.
- Voice cloning speaks one request at a time, and so does the preset under Windows.

For the preset, the same seed gives exactly the same audio only while no other request is spoken. Requests spoken together are computed in one batch, which changes the rounding.

### Watermark

The preset adds a watermark to the generated audio. The clone adds one too.

CLI:

```sh
multimodal run chatterbox-turbo 'Hello there.' -o watermarked.wav
```

HTTP:

```sh
curl -fsS http://127.0.0.1:8000/v1/audio/speech \
  -H 'Content-Type: application/json' \
  -d '{"model":"chatterbox-turbo","input":"Hello there.","response_format":"wav"}' \
  -o watermarked.wav
```

## Precisions and memory

### Preset

The preset defaults to `q8_0`. It also offers `f32`, `bf16`, `f16` and `q4_k`.

| CUDA on | Device memory with `q8_0` |
| --- | --- |
| Linux | Up to 3.8 GB |
| Windows | Up to 3.1 GB |

| CPU | Precision | Time per second of speech |
| --- | --- | --- |
| x86-64 Linux, 6-core desktop processor | `q8_0` | Faster than real time |
| x86-64 Linux, 6-core desktop processor | Others | About 1.5 to 2.3 s |
| Apple M6 Mac | `q8_0` | 0.3 s |
| Apple M6 Mac | `f16`, `q4_k`, `f32` | 1.0 to 1.4 s |
| Apple M6 Mac | `bf16` | 4.7 s |

### Clone

The CPU clone offers `f32`, `bf16`, `f16`, `q8_0` and `q4_k`. Its encoders stay `f32`.

| CPU clone on | Default |
| --- | --- |
| Linux ARM64 | `q8_0`, the highest precision that leaves a 4 GB machine room for the system |
| Android | `q4_k` |
| Other CPUs | `f32` |

On the Apple M6 Mac the clone takes 0.7 to 1.0 s per second of speech, and 3.0 s with `bf16`.

| Clone with CUDA | `f32` | `q8_0` |
| --- | --- | --- |
| GPU memory, Linux | About 5.2 GB | 4.1 GB |
| GPU memory, Windows, 55-second reference | Up to 5.8 GB | 4.7 GB |

- On Linux, add `--device cpu` on a smaller card.
- Under Windows, the preset and the clone use the CPU by themselves when the first GPU has less memory free than the model needs.
- An L4 under Windows takes about 0.4 seconds of work per second of audio. The CPU of the same machine takes 2.5 to 3.4.

### Clone on ARM64

An 8-core ARM64 server with an 11 s reference. The long text is 1,900 characters, about 110 s of speech.

| Precision | Peak memory, short sentences | Peak memory, long text | Seconds of work per second of audio |
|---|---|---|---|
| `f32` | 4.8 GB | 4.8 GB | 1.05 |
| `bf16` | 3.9 GB | 3.9 GB | 5.6 |
| `f16` | 3.8 GB | 4.0 GB | 0.88 |
| `q8_0` (ARM64 default) | 3.4 GB | 3.6 GB | 0.91 |
| `q4_k` | 3.0 GB | 3.3 GB | 0.91 |

`f32` and `bf16` are slower than real time there.

Under a memory limit without swap, on the long text:

| Precision | Result |
| --- | --- |
| `f32` | Stops at 4 GiB |
| `f16` | Runs at 4 GiB with 0.2 GiB to spare. Stops at 3.5 GiB or with a 60 s reference |
| `q8_0` | Runs at 3.5 GiB. A 60 s reference needs more, so on a 4 GB board keep the reference short |

### Clone on a Windows server

8 cores (Xeon Platinum 8488C), 12 s reference, short sentences.

| Precision | Seconds of work per second of audio | Peak memory |
| --- | --- | --- |
| `f32` | 1.4 | 5.5 GB |
| `bf16` | 1.4 | 3.8 GB |
| `f16` | 1.3 | 3.8 GB |
| `q8_0` | 1.1 | 3.3 GB |
| `q4_k` | 1.1 | 3.0 GB |

[Build from source](../build.md#development-builds).
