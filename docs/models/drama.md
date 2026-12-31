# Drama3 Small text-to-speech

## Run it

Pull the model, then start [`multimodal serve`](../server.md) in another terminal for the HTTP examples.

```sh
multimodal pull drama
multimodal serve
```

### Text to speech

Drama3 reads a prompt and returns a 44.1 kHz WAV.

```sh
multimodal run drama 'Hello there.' -o speech.wav
```

```sh
curl -fsS http://127.0.0.1:8000/v1/audio/speech \
  -H 'Content-Type: application/json' \
  -d '{"model":"drama","input":"Hello there.","response_format":"wav"}' \
  -o speech.wav
```

### Expression tags

Put a cue such as `[small laugh]` in the text. The Linux CPU pack accepts expression tags.

```sh
multimodal run drama '[small laugh] Hello there.' -o speech.wav
```

```sh
curl -fsS http://127.0.0.1:8000/v1/audio/speech \
  -H 'Content-Type: application/json' \
  -d '{"model":"drama","input":"[small laugh] Hello there.","response_format":"wav"}' \
  -o speech.wav
```

### Voice cloning

The Linux CPU pack accepts a reference recording per request. Save a mono PCM WAV up to 60 seconds long as `reference.wav` and save its exact words as `reference.txt`.

```sh
multimodal run drama 'Hello there.' --in ref_audio=reference.wav --in ref_text=reference.txt -o clone.wav
```

The HTTP example uses `jq`.

```sh
base64 < reference.wav | tr -d '\n' | jq -Rs --rawfile transcript reference.txt \
  '{"model":"drama","input":"Hello there.","reference_text":$transcript,"response_format":"wav","reference_audio_b64":.}' |
  curl -fsS http://127.0.0.1:8000/v1/audio/speech \
    -H 'Content-Type: application/json' --data-binary @- -o clone.wav
```

## Precision and memory

The Small pack uses `iq3_xxs`. Peak memory varies by device.

On Android, enable disk-backed experts. See [Android setup](../hardware/android.md) and [build from source](../build.md#development-builds).
