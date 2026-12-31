# OmniVoice text-to-speech

OmniVoice turns text into speech. It can also design a voice from traits or clone one from a recording.

## Models

| Model | Precision | Licence |
| --- | --- | --- |
| `omnivoice` | `q8_0` | [Non-commercial](../licences.md) |

## Run it

Pull the model, then start [`multimodal serve`](../server.md) in another terminal for the HTTP examples.

```sh
multimodal pull omnivoice
multimodal serve
```

CPU threads:

- On Linux x86-64, CPU runs use up to 20 threads, one per available physical core. Other CPUs use 2.
- The CPU [benchmarks](../benchmarks.md) use `multimodal serve --threads 8`.

### Text to speech

Use a full sentence for speech without a voice reference or description. For a short phrase, try [describing a voice](#voice-design) or [adding a reference recording](#voice-cloning).

CLI:

```sh
multimodal run omnivoice 'Hello there. Welcome aboard, and thank you for travelling with us today.' --seed 42 -o speech.wav
```

HTTP:

```sh
curl -fsS http://127.0.0.1:8000/v1/audio/speech \
  -H 'Content-Type: application/json' \
  -d '{"model":"omnivoice","input":"Hello there. Welcome aboard, and thank you for travelling with us today.","seed":42,"response_format":"wav"}' \
  -o speech.wav
```

The seed is optional. On the same computer, the same seed gives the same audio at any `--threads`.

### Languages

Pass a language code to guide pronunciation. The Linux CPU pack accepts a language hint.

CLI:

```sh
multimodal run omnivoice 'Bonjour tout le monde. Le train pour la mer part demain matin de bonne heure.' --language fr -o speech.wav
```

HTTP:

```sh
curl -fsS http://127.0.0.1:8000/v1/audio/speech \
  -H 'Content-Type: application/json' \
  -d '{"model":"omnivoice","input":"Bonjour tout le monde. Le train pour la mer part demain matin de bonne heure.","language":"fr","response_format":"wav"}' \
  -o speech.wav
```

### Voice design

On Linux CPU, give comma-separated traits such as age, pitch and accent.

CLI:

```sh
multimodal run omnivoice 'Hello there.' --instructions 'female, young adult, moderate pitch, british accent' -o design.wav
```

HTTP:

```sh
curl -fsS http://127.0.0.1:8000/v1/audio/speech \
  -H 'Content-Type: application/json' \
  -d '{"model":"omnivoice","input":"Hello there.","control":{"instruct":"female, young adult, moderate pitch, british accent"},"response_format":"wav"}' \
  -o design.wav
```

### Voice cloning

OmniVoice uses your recording to reproduce a voice. Save a mono PCM WAV up to 60 seconds long as `reference.wav` and save its exact words as `reference.txt`.

CLI:

```sh
multimodal run omnivoice 'Hello there.' --in ref_audio=reference.wav --in ref_text=reference.txt -o clone.wav
```

HTTP (the example uses `jq`):

```sh
base64 < reference.wav | tr -d '\n' | jq -Rs --rawfile transcript reference.txt \
  '{"model":"omnivoice","input":"Hello there.","reference_text":$transcript,"response_format":"wav","reference_audio_b64":.}' |
  curl -fsS http://127.0.0.1:8000/v1/audio/speech \
    -H 'Content-Type: application/json' --data-binary @- -o clone.wav
```

To transcribe a reference locally, use a [source build](../build.md#development-builds) with the Whisper plugin and set the model option `reference_transcriber_pack` to a Whisper GGUF.

### Several requests at once

On NVIDIA and AMD GPUs, `multimodal serve` speaks short requests that arrive together in one batch.

- The batch holds as many as the GPU finishes in about a second, at most 8. A small card may take them one at a time.
- Send requests in parallel; there is nothing to set.
- These are spoken on their own: a long text, a request that sets `duration_sec`, and every request when `session_options` sets `mem_saver`.
- On these GPUs one sentence lasts at most 399 s. A longer one is refused.

The same seed gives the same audio only while no other request is spoken. Requests spoken together are computed in one batch, which changes the rounding and with it the sampled voice frames. To repeat an audio file exactly, send one request at a time.

## Precision and memory

The pack uses `q8_0` weights. Peak memory varies by device.

The first voice cloning request loads the voice encoder. So it takes a moment longer, and the GPU uses about 0.4 GB more from then on.
