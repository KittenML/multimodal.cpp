# VoxCPM2 text-to-speech

[VoxCPM2](https://huggingface.co/openbmb/VoxCPM2) (OpenBMB, Apache-2.0) makes 48 kHz speech in 30 languages, designs a voice from a description and clones a voice from a recording.

## Run it

Pull the model, then start [`multimodal serve`](../server.md) in another terminal for the HTTP examples.

```sh
multimodal pull voxcpm2
multimodal serve
```

### Text to speech

```sh
multimodal run voxcpm2 'Hello there. Welcome aboard, and thank you for travelling with us today.' --seed 42 -o speech.wav
```

```sh
curl -fsS http://127.0.0.1:8000/v1/audio/speech \
  -H 'Content-Type: application/json' \
  -d '{"model":"voxcpm2","input":"Hello there. Welcome aboard, and thank you for travelling with us today.","seed":42,"response_format":"wav"}' \
  -o speech.wav
```

The model takes the language from the text; there is no language setting. It has no preset voices: without a description or a recording it picks a voice, and the seed changes it.

On an [iPhone connected by USB](../hardware/iphone.md), run `multimodal run voxcpm2:q8_0 'Hello there.' --device iphone -o speech.wav`. The iPhone runner also supports `bf16` and `f16`.

### Voice design

Describe the voice in your own words.

```sh
multimodal run voxcpm2 'Hello there.' --instructions 'A young woman, gentle and sweet voice.' -o design.wav
```

```sh
curl -fsS http://127.0.0.1:8000/v1/audio/speech \
  -H 'Content-Type: application/json' \
  -d '{"model":"voxcpm2","input":"Hello there.","instructions":"A young woman, gentle and sweet voice.","response_format":"wav"}' \
  -o design.wav
```

### Voice cloning

Save a WAV of up to 60 seconds as `reference.wav`. With its exact words in `reference.txt`, the recording is used both as the voice and as speech to continue from, which follows the original closely.

```sh
multimodal run voxcpm2 'Hello there.' --in ref_audio=reference.wav --in ref_text=reference.txt -o clone.wav
```

The HTTP example uses `jq`.

```sh
base64 < reference.wav | tr -d '\n' | jq -Rs --rawfile transcript reference.txt \
  '{"model":"voxcpm2","input":"Hello there.","reference_text":$transcript,"response_format":"wav","reference_audio_b64":.}' |
  curl -fsS http://127.0.0.1:8000/v1/audio/speech \
    -H 'Content-Type: application/json' --data-binary @- -o clone.wav
```

Without a transcript only the voice is copied, and a description may add a style:

```sh
multimodal run voxcpm2 'Hello there.' --in ref_audio=reference.wav --instructions 'slightly faster, cheerful' -o clone.wav
```

`clone_mode` chooses the way the recording is used: `reference` (voice only), `continuation` (continue the recording; needs its words) or `ultimate` (both; the default with a transcript).

## Settings

With `multimodal run`, `--seed` and `--instructions` are options; give the others as `--set name=value`. In a request, each is a field, under `control` unless noted.

| Setting | Default | Meaning |
|---|---|---|
| `seed` (top level) | random | Same seed, same audio on the same computer |
| `cfg_scale` (top level) | 2.0 | How closely the voice follows the text and voice prompt, 0 to 20 |
| `max_new_tokens` (top level) | by text length, at most 4096 for each part | Most audio patches of 0.16 s for the whole text; speech that reaches it is an error |
| `chunk_chars` | 800 | Longer text is read in parts, in one voice: whole sentences where they fit, else up to a clause or word; 0 reads it in one piece |
| `inference_timesteps` | 10 | Flow-matching steps, 1 to 100 |
| `min_len` | 2 | Shortest answer, in patches |
| `retry_badcase` | true | Redo an answer that runs far too long; a streamed answer cannot be redone, so on the page **Play while it is made** starts off |
| `retry_badcase_max_times` | 3 | |
| `retry_badcase_ratio_threshold` | 6.0 | Patches per text token that count as too long; speech that still reaches it is an error |
| `clone_mode` | see above | |
| `reference_text` (top level) | none | The exact words of the recording |

Set `"stream":true` to get audio while it is made. Without it, the audio comes when it is finished.
