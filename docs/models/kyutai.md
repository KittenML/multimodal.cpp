# Kyutai TTS

## Run it

Pull the model, then start [`multimodal serve`](../server.md) in another terminal for the HTTP examples.

```sh
multimodal pull kyutai --device cpu
multimodal serve --device cpu
```

### Text to speech

The model runs on CPUs: Linux, Windows, Apple silicon Macs and Android phones.

```sh
multimodal run kyutai 'Hello there.' -o speech.wav
```

```sh
curl -fsS http://127.0.0.1:8000/v1/audio/speech \
  -H 'Content-Type: application/json' \
  -d '{"model":"kyutai","input":"Hello there.","response_format":"wav"}' \
  -o speech.wav
```

### Preset voice

The CPU pack includes the CC0 `0a67` voice.

```sh
multimodal run kyutai 'Hello there.' --voice 0a67 -o speech.wav
```

```sh
curl -fsS http://127.0.0.1:8000/v1/audio/speech \
  -H 'Content-Type: application/json' \
  -d '{"model":"kyutai","input":"Hello there.","voice":"0a67","response_format":"wav"}' \
  -o speech.wav
```

### Languages

The CPU pack reads English and French. Use text in the language you want.

```sh
multimodal run kyutai 'Bonjour, comment allez-vous ?' --voice 0a67 -o french.wav
```

```sh
curl -fsS http://127.0.0.1:8000/v1/audio/speech \
  -H 'Content-Type: application/json' \
  -d '{"model":"kyutai","input":"Bonjour, comment allez-vous ?","voice":"0a67","response_format":"wav"}' \
  -o french.wav
```

### Streaming

The CPU pack emits raw 24 kHz PCM as it generates speech.

```sh
multimodal run kyutai 'Bonjour, comment allez-vous ?' --voice 0a67 --stream -o french.pcm
```

```sh
curl -fsSN http://127.0.0.1:8000/v1/audio/speech \
  -H 'Content-Type: application/json' \
  -d '{"model":"kyutai","input":"Bonjour, comment allez-vous ?","voice":"0a67","stream":true,"response_format":"pcm"}' \
  -o french.pcm
```

## Precision and memory

The pack uses `bf16` weights, a 4.3 GB download. It takes 4 to 6 GB of memory.

On an ARM64 computer or a phone, it can take longer to generate speech than to play it, so streamed playback pauses. `--threads` does not change its speed. Phones with less than 12 GB of memory are not verified.

The weights are CC BY 4.0. [Licences](../licences.md) · [Build from source](../build.md#development-builds)
