# OmniVoice text-to-speech

The weights are for non-commercial use only. See [Licences](../licences.md).

## Run it

Pull the model, then start [`multimodal serve`](../server.md) in another terminal for the HTTP examples.

```sh
multimodal pull omnivoice
multimodal serve
```

### Text to speech

Use a full sentence. For a short phrase, [describe a voice](#voice-design) or [add a recording](#voice-cloning).

```sh
multimodal run omnivoice 'Hello there. Welcome aboard, and thank you for travelling with us today.' --seed 42 -o speech.wav
```

```sh
curl -fsS http://127.0.0.1:8000/v1/audio/speech \
  -H 'Content-Type: application/json' \
  -d '{"model":"omnivoice","input":"Hello there. Welcome aboard, and thank you for travelling with us today.","seed":42,"response_format":"wav"}' \
  -o speech.wav
```

`speed` makes it slower or faster, from 0.5 to 2: `--set speed=0.9`, or `"speed":0.9` over HTTP.

### Languages

Pass a language code to guide pronunciation. The Linux CPU pack accepts a language hint.

```sh
multimodal run omnivoice 'Bonjour tout le monde. Le train pour la mer part demain matin de bonne heure.' --language fr -o speech.wav
```

```sh
curl -fsS http://127.0.0.1:8000/v1/audio/speech \
  -H 'Content-Type: application/json' \
  -d '{"model":"omnivoice","input":"Bonjour tout le monde. Le train pour la mer part demain matin de bonne heure.","language":"fr","response_format":"wav"}' \
  -o speech.wav
```

### Voice design

On Linux CPU, give comma-separated traits such as age, pitch and accent.

```sh
multimodal run omnivoice 'Hello there.' --instructions 'female, young adult, moderate pitch, british accent' -o design.wav
```

```sh
curl -fsS http://127.0.0.1:8000/v1/audio/speech \
  -H 'Content-Type: application/json' \
  -d '{"model":"omnivoice","input":"Hello there.","control":{"instruct":"female, young adult, moderate pitch, british accent"},"response_format":"wav"}' \
  -o design.wav
```

### Voice cloning

Save a mono PCM WAV of up to 60 seconds as `reference.wav`, and its exact words as `reference.txt`. The HTTP example uses `jq`.

```sh
multimodal run omnivoice 'Hello there.' --in ref_audio=reference.wav --in ref_text=reference.txt -o clone.wav
```

```sh
base64 < reference.wav | tr -d '\n' | jq -Rs --rawfile transcript reference.txt \
  '{"model":"omnivoice","input":"Hello there.","reference_text":$transcript,"response_format":"wav","reference_audio_b64":.}' |
  curl -fsS http://127.0.0.1:8000/v1/audio/speech \
    -H 'Content-Type: application/json' --data-binary @- -o clone.wav
```

### Several requests at once

On NVIDIA and AMD GPUs, `multimodal serve` speaks up to 8 short requests together. A seed then no longer gives exactly the same sound. On these GPUs, one sentence can be at most 399 s of speech: a longer one is refused.

On an x86-64 Linux CPU it uses up to 20 threads, on other CPUs 2; `--threads` changes that.

## Precision and memory

The pack uses `q8_0` weights, a 1.4 GB download. It takes about 1.8 GB on a CPU and 2.2 GB on a GPU, and 0.4 GB more after the first clone, which also takes longer.

To transcribe a reference locally, use a [source build](../build.md#development-builds) with the Whisper plugin and set the model option `reference_transcriber_pack` to a Whisper GGUF.
