# ZONOS3-Mini

ZONOS3-Mini turns English text into 44.1 kHz speech with preset or cloned voices.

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

Text is read as written, so spell out numbers and abbreviations.

### Preset voices

The default voice is `Imogen`. Others: `Cillian`, `Jett`, `Morgana`, `Rupert`, `Sakura`, `Savannah`, `Thaddeus`, `Willow`, `Wyatt`, `Gaspard`, `Liesel`, `Wolfgang`, `Ananya`, `Arjun`, `Ginevra`, `Lorenzo`, `Minjun`, `Seoyeon`, `Haoran`, `Meilin`, `Leonor`, `Thiago`, `Rodrigo`, `Ximena`, `Chaitanya` and `Sravya`.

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

Save a PCM WAV of the voice, at most 60 seconds and 6 MB, as `reference.wav`. A few seconds of clear speech are enough; no transcript is needed.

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

The defaults are `temperature` 0.75, `top_k` 80, `top_p` 0.69, `min_p` 0 (off), `repetition_penalty` 2.4 and `max_new_tokens` 2000, about two minutes of speech. The limit applies to each part of a long text; speech that reaches it before it ends is an error.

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

## Precisions and memory

`q4_0` is the default: the publisher's mix of 4-bit and 8-bit weights. `q8_0`, `f16`, `bf16` and `f32` are also offered. The default uses about 1.1 GB of host memory on CPU, or 1.5 GB of GPU memory for one request.

On an NVIDIA or AMD GPU, `multimodal serve` speaks up to 64 requests at once. On Linux, NVIDIA GPUs older than compute capability 7.5 (GeForce RTX 20 series, T4) use the CPU.

## Not supported yet

Support is partial.

- No text normalization, cloning from the raw recording (`reference` speaker mode), speech editing, accents, pause markers or steering.
- A text of more than 300 characters is read in parts, cut at sentence ends where there are any. A part can still stop early, so check the audio of a long text.
- Only English has been checked.
- Windows has not been run, and NVIDIA GPUs are not offered there yet. Android and iPhone have only run `q4_0`.

[Build from source](../build.md#development-builds).
