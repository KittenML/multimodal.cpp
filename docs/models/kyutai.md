# Kyutai TTS

## Run it

Pull the model, then start [`multimodal serve`](../server.md) in another terminal for the HTTP examples.

```sh
multimodal pull kyutai --device cpu
multimodal serve --device cpu
```

### Text to speech

Send a complete prompt to the CPU pack, on Linux x86-64 or ARM64, or an Android phone.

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

The pack stores `bf16` weights. CPU inference computes in FP32. Peak memory depends on text length. On a Galaxy S25 with 12 GB, one sentence peaks at about 3.8 GB and takes two to
three times as long to generate as to play, so streamed playback pauses. Phones with less than 12 GB have not been run.

On an 8-core ARM64 Linux server, peak resident memory is about 4.0 GB for one sentence or a 1,900-character text, and generation takes 1.2 times as long as playback. Under a 3.5 GiB memory limit without swap it still runs, at about 1.5 times, because the weights are read from disk as needed.

[Build from source](../build.md#development-builds).
