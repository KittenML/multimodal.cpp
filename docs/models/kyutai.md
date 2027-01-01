# Kyutai TTS

Kyutai TTS turns English and French text into speech.

## Models

| Model | Weights | Voice |
| --- | --- | --- |
| `kyutai` (CPU pack) | `bf16` | The CC0 `0a67` voice |

## Run it

Pull the model, then start [`multimodal serve`](../server.md) in another terminal for the HTTP examples.

```sh
multimodal pull kyutai --device cpu
multimodal serve --device cpu
```

### Text to speech

Send a complete prompt to the CPU pack, on Linux x86-64 or ARM64, a Mac with Apple silicon or an Android phone.

CLI:

```sh
multimodal run kyutai 'Hello there.' -o speech.wav
```

HTTP:

```sh
curl -fsS http://127.0.0.1:8000/v1/audio/speech \
  -H 'Content-Type: application/json' \
  -d '{"model":"kyutai","input":"Hello there.","response_format":"wav"}' \
  -o speech.wav
```

### Preset voice

The CPU pack includes the CC0 `0a67` voice.

CLI:

```sh
multimodal run kyutai 'Hello there.' --voice 0a67 -o speech.wav
```

HTTP:

```sh
curl -fsS http://127.0.0.1:8000/v1/audio/speech \
  -H 'Content-Type: application/json' \
  -d '{"model":"kyutai","input":"Hello there.","voice":"0a67","response_format":"wav"}' \
  -o speech.wav
```

### Languages

The CPU pack reads English and French. Use text in the language you want.

CLI:

```sh
multimodal run kyutai 'Bonjour, comment allez-vous ?' --voice 0a67 -o french.wav
```

HTTP:

```sh
curl -fsS http://127.0.0.1:8000/v1/audio/speech \
  -H 'Content-Type: application/json' \
  -d '{"model":"kyutai","input":"Bonjour, comment allez-vous ?","voice":"0a67","response_format":"wav"}' \
  -o french.wav
```

### Streaming

The CPU pack emits raw 24 kHz PCM as it generates speech.

CLI:

```sh
multimodal run kyutai 'Bonjour, comment allez-vous ?' --voice 0a67 --stream -o french.pcm
```

HTTP:

```sh
curl -fsSN http://127.0.0.1:8000/v1/audio/speech \
  -H 'Content-Type: application/json' \
  -d '{"model":"kyutai","input":"Bonjour, comment allez-vous ?","voice":"0a67","stream":true,"response_format":"pcm"}' \
  -o french.pcm
```

## Precision and memory

The pack stores `bf16` weights. CPU inference computes in FP32. Peak memory depends on text length.

| Device | Peak memory | Time to generate against time to play |
| --- | --- | --- |
| Galaxy S25 with 12 GB | About 3.8 GB, one sentence | Two to three times as long, so streamed playback pauses |
| Apple M6 Mac with 16 GB | About 3.8 GB resident, footprint about 0.4 GB (the mapped weights are not counted) | Faster than it plays |
| 8-core ARM64 Linux server | About 4.0 GB resident, one sentence or a 1,900-character text | About 1.2 times as long, with a warm server or on the long text |

## Kyutai notes

- Long text is read in parts, with splits at sentence boundaries where possible.
- Phones with less than 12 GB have not been run. It has not been run on a Raspberry Pi.
- On the ARM64 server, a one-sentence `multimodal run` that has to read the weights from disk takes two to three times as long.
- On that server, under a 3600 MiB memory limit without swap it still runs, because the weights are read from disk as needed. The long text then takes about 1.5 times as long to generate as to play.
- The [benchmarks](../benchmarks.md) use `multimodal serve --device cpu --threads 8` on a CPU.
- Kyutai sets its own CPU threads, so `--threads` does not change its speed there.
- On an x86-64 CPU, one seed gives the same audio with `--threads 2` and `--threads 8`.

[Build from source](../build.md#development-builds).
