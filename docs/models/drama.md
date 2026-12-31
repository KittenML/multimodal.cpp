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

On a Linux CPU or an NVIDIA GPU, save a mono PCM WAV of up to 60 seconds as `reference.wav`, and its exact words as `reference.txt`.

```sh
multimodal run drama 'Hello there.' --in ref_audio=reference.wav --in ref_text=reference.txt -o clone.wav
```

```sh
base64 < reference.wav | tr -d '\n' | jq -Rs --rawfile transcript reference.txt \
  '{"model":"drama","input":"Hello there.","reference_text":$transcript,"response_format":"wav","reference_audio_b64":.}' |
  curl -fsS http://127.0.0.1:8000/v1/audio/speech \
    -H 'Content-Type: application/json' --data-binary @- -o clone.wav
```

### Settings

Drama3 can skip a sentence or pause for long in a long text. These settings help against it, but it can still happen.

```sh
multimodal run drama 'A long story.' --seed 42 --set max_pause_frames=20 -o speech.wav
```

```sh
curl -fsS http://127.0.0.1:8000/v1/audio/speech \
  -H 'Content-Type: application/json' \
  -d '{"model":"drama","input":"A long story.","seed":42,"response_format":"wav","control":{"max_pause_frames":20}}' \
  -o speech.wav
```

| Setting | What it does | Default |
| --- | --- | --- |
| `seed` | Repeats a result on the same device with the same `cpu_expert_layers` | random |
| `text_chunk_mode` | `sentence` speaks about a sentence at a time. `tag_aware` takes up to 128 characters, which is faster but skips more | `sentence`; `tag_aware` for a clone |
| `max_pause_frames` | Longest pause; 10 is about half a second. 0 removes the limit | 10 |
| `long_take_retries` | How often to try again when a short text gives far too much silence | 2 |

## Precision and memory

The Small pack uses `iq3_xxs`, a 10.5 GB download, and about 11 GB of memory. On an NVIDIA GPU, it moves layers to the CPU by itself when the card has less free:

| Free GPU memory | Layers on the CPU | Peak GPU memory, text | Peak, cloning 46-58 s |
| --- | --- | --- | --- |
| 22 GiB or more | 0 | 11.5 GiB | 14 GiB |
| 11 to 22 GiB | 4 | 10.8 GiB | 14 GiB |
| 9 to 11 GiB | 32 | 8.1 GiB | 10.9 GiB |
| under 9 GiB | 40 | 6.1 GiB | 9.7 GiB |

Choose the number yourself with `--set cpu_expert_layers=N` (0 to 40) for `run` or `serve`. More layers save memory and take longer. To clone a long recording with less free than the last column, use 32 with 11 to 14 GiB free, or 40 with about 10. Below about 9.7 GiB, as on an 8 GB card, use a shorter recording.

On a CPU, Drama3 uses 2 to 4 threads; `--threads` changes that.

On Android, enable disk-backed experts: see [Android setup](../hardware/android.md). [Licences](../licences.md) · [Build from source](../build.md#development-builds)
