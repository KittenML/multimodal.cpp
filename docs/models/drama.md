# Drama3 Small text-to-speech

Drama3 Small turns text into speech.

## Models

| Model | Precision |
| --- | --- |
| `drama` | `iq3_xxs` |

## Run it

Pull the model, then start [`multimodal serve`](../server.md) in another terminal for the HTTP examples.

```sh
multimodal pull drama
multimodal serve
```

CPU threads:

- On a Linux x86-64 CPU the model computes on one thread for each physical core, from 2 to 4. Other CPUs use 2.
- `--threads` overrides this.
- The CPU [benchmarks](../benchmarks.md) use `multimodal serve --threads 8`.

### Text to speech

Drama3 reads a prompt and returns a 44.1 kHz WAV.

CLI:

```sh
multimodal run drama 'Hello there.' -o speech.wav
```

HTTP:

```sh
curl -fsS http://127.0.0.1:8000/v1/audio/speech \
  -H 'Content-Type: application/json' \
  -d '{"model":"drama","input":"Hello there.","response_format":"wav"}' \
  -o speech.wav
```

To set the random seed, use `--seed 42` or send `"seed": 42` over HTTP. Changing the [expert placement](#precision-and-memory) can change the audio even with the same seed.

### Expression tags

Put a cue such as `[small laugh]` in the text. The Linux CPU pack accepts expression tags.

CLI:

```sh
multimodal run drama '[small laugh] Hello there.' -o speech.wav
```

HTTP:

```sh
curl -fsS http://127.0.0.1:8000/v1/audio/speech \
  -H 'Content-Type: application/json' \
  -d '{"model":"drama","input":"[small laugh] Hello there.","response_format":"wav"}' \
  -o speech.wav
```

### Voice cloning

The Linux CPU pack accepts a reference recording per request. Save a mono PCM WAV up to 60 seconds long as `reference.wav` and save its exact words as `reference.txt`.

CLI:

```sh
multimodal run drama 'Hello there.' --in ref_audio=reference.wav --in ref_text=reference.txt -o clone.wav
```

HTTP (the example uses `jq`):

```sh
base64 < reference.wav | tr -d '\n' | jq -Rs --rawfile transcript reference.txt \
  '{"model":"drama","input":"Hello there.","reference_text":$transcript,"response_format":"wav","reference_audio_b64":.}' |
  curl -fsS http://127.0.0.1:8000/v1/audio/speech \
    -H 'Content-Type: application/json' --data-binary @- -o clone.wav
```

### Long text

Drama3 can fall silent or stop at the end of a sentence or at a tag, and skip what follows. It therefore generates long text about a sentence at a time, except with a cloned voice. A sentence shorter than 32 characters usually shares a generation with another, and a tag at the end joins the sentence before it. So a sentence can still be skipped. Long pauses can still happen.

| Setting | Default | What it does |
| --- | --- | --- |
| `text_chunk_mode` | `sentence` (`tag_aware` with a cloned voice) | See below |
| `max_pause_frames` | `10`, about half a second | After this many known silent frames in a row, the next frame cannot be another one. `0` removes the limit |
| `long_take_retries` | `2` | Makes a generation again when it is mostly silence. `0` turns this off |

`text_chunk_mode`:

- `sentence` ends each generation at the first sentence end past 32 characters. It passes over stops that may be inside a sentence, such as "Mr.", "at 10." or one before a lowercase word. If the text would then pass 128 characters, that stretch is cut at every stop.
- `tag_aware` packs sentences up to 128 characters. It is the default with a cloned voice, where it takes less time. With the default voice it skips more sentences in long text.

`long_take_retries`:

- Drama3 can also fall silent part way and not finish, so a short text answers with a long stretch of silence.
- A generation longer than 18 seconds, and longer than 10 seconds plus 1.2 seconds a word, is dropped and made again, up to this many times.
- The last try has no such limit, so audio is not cut short by it.

CLI:

```sh
multimodal run drama 'A long story.' --set max_pause_frames=20 --set text_chunk_mode=tag_aware -o speech.wav
```

HTTP:

```sh
curl -fsS http://127.0.0.1:8000/v1/audio/speech \
  -H 'Content-Type: application/json' \
  -d '{"model":"drama","input":"A long story.","response_format":"wav","control":{"max_pause_frames":20}}' \
  -o speech.wav
```

## Precision and memory

The Small pack uses `iq3_xxs`. Peak memory varies by device.

On an NVIDIA GPU, the experts of the first of the model's 40 MoE layers can run on the CPU, which saves GPU memory and costs speed. The free GPU memory picks how many when the model loads:

| Free GPU memory | Layers on the CPU | Peak GPU memory, text | Peak, cloning a 46-58 s recording | Time for the same audio |
| --- | --- | --- | --- | --- |
| 22 GiB or more | 0 | 11.5 GiB | 14 GiB | 0.7 times |
| 11 to 22 GiB | 4 | 10.8 GiB | 14 GiB | 1 |
| 9 to 11 GiB | 32 | 8.1 GiB | 10.9 GiB | 2.8 times |
| under 9 GiB | 40 | 6.1 GiB | 9.7 GiB | 3.4 times |

The peaks and times are from an RTX 4090 with text of up to 3,900 characters.

- To choose yourself, pass `--set cpu_expert_layers=N` (0 to 40) to `multimodal run` or `serve`, or send `cpu_expert_layers` with the request that loads the model.
- Different placements give different audio for one seed: set `cpu_expert_layers` to pin one.
- ROCm uses 4.

## Drama notes

Cloning a long recording takes more memory than text. If less is free than the cloning column shows, choose more layers:

| Free GPU memory | `cpu_expert_layers` |
| --- | --- |
| 11 to 14 GiB | 32 |
| About 10 GiB | 40 |
| Below about 9.7 GiB, which includes every 8 GB card | No setting fits a 46-58 s recording: use a shorter one |

On Android, enable disk-backed experts. See [Android setup](../hardware/android.md) and [build from source](../build.md#development-builds).
