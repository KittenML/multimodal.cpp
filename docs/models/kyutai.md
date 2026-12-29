# Kyutai TTS

## Run it

Pull the model, then start [`multimodal serve`](../server.md) in another terminal for the HTTP examples.

```sh
multimodal pull kyutai --device cpu
multimodal serve --device cpu
```

### Text to speech

Send a complete prompt to the CPU pack, on Linux x86-64 or ARM64, a Mac with Apple silicon or an Android phone.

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

The [benchmarks](../benchmarks.md) use `multimodal serve --device cpu --threads 8` on a CPU. Kyutai sets its own CPU threads, so `--threads` does not change its speed there. On an x86-64 CPU, one seed gives the same audio with `--threads 2` and `--threads 8`.
three times as long to generate as to play, so streamed playback pauses. Phones with less than 12 GB have not been run. On an Apple M6 Mac with 16 GB it also peaks at about 3.8 GB resident, with a footprint of about 0.4 GB (the mapped weights are not counted), and generates faster than it plays.

On an 8-core ARM64 Linux server, peak resident memory is about 4.0 GB for one sentence or a 1,900-character text. With a warm server, or on the long text, generation takes about 1.2 times as long as playback. A one-sentence `multimodal run` that has to read the weights from disk takes two to three times as long. Under a 3600 MiB memory limit without swap it still runs, because the weights are read from disk as needed, but the long text then takes about 1.5 times as long to generate as to play. It has not been run on a Raspberry Pi.

[Build from source](../build.md#development-builds).
