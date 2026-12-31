# Chatterbox and Chatterbox Multilingual text-to-speech

[Resemble AI's Chatterbox](https://huggingface.co/ResembleAI/chatterbox) (MIT). `chatterbox` speaks English;
`chatterbox-multilingual` (the V3 weights) speaks 22 other languages as well. Audio is 24 kHz mono and carries the
publisher's Perth watermark.

[Chatterbox benchmarks](../benchmarks/chatterbox.md) · [Chatterbox Multilingual benchmarks](../benchmarks/chatterbox-multilingual.md)

## Run it

Pull the model, then start [`multimodal serve`](../server.md) in another terminal for the HTTP examples.

```sh
multimodal pull chatterbox
multimodal serve
```

```sh
multimodal run chatterbox 'Hello there.' -o speech.wav
```

```sh
curl -fsS http://127.0.0.1:8000/v1/audio/speech \
  -H 'Content-Type: application/json' \
  -d '{"model":"chatterbox","input":"Hello there.","response_format":"wav"}' \
  -o speech.wav
```

### Languages

```sh
multimodal run chatterbox-multilingual 'Bonjour à tous.' --language fr -o speech.wav
```

`ar`, `da`, `de`, `el`, `en`, `es`, `fi`, `fr`, `he`, `hi`, `it`, `ja`, `ko`, `ms`, `nl`, `no`, `pl`, `pt`, `ru`,
`sv`, `sw`, `tr` and `zh`. Japanese must be written in kana: text with kanji is refused. Chinese is read character by
character, without word segmentation.

### Voice cloning

A PCM WAV of the voice, 0.5 to 60 seconds long; no transcript is needed. The first 10 seconds drive the speech.

```sh
multimodal run chatterbox 'Hello there.' --in ref_audio=reference.wav -o clone.wav
```

```sh
printf '{"model":"chatterbox","input":"Hello there.","response_format":"wav","reference_audio_b64":"%s"}' \
  "$(base64 < reference.wav | tr -d '\n')" |
  curl -fsS http://127.0.0.1:8000/v1/audio/speech \
    -H 'Content-Type: application/json' --data-binary @- -o clone.wav
```

### Settings

| Setting | Default | Meaning |
|---|---:|---|
| `exaggeration` | 0.5 | How strongly emotion is acted. |
| `cfg_weight` (HTTP `cfg_scale`) | 0.5 | Classifier-free guidance; 0 turns it off. |
| `temperature` | 0.8 | 0 always takes the most likely token. |
| `top_p` | 1.0 | Nucleus sampling. |
| `min_p` | 0.05 | Drops tokens far less likely than the best one. |
| `repetition_penalty` | 1.2 | Penalises tokens already spoken. |
| `max_new_tokens` | 1000 | Upper bound on speech tokens (40 ms each). |
| `seed` | random | Fixes the draw. |

```sh
multimodal run chatterbox 'Hello there.' --set exaggeration=0.7 --set cfg_weight=0.3 --seed 1 -o speech.wav
```

## Limits

- Voice conversion, which the publisher's package also offers, is not available.
- One request is generated at a time, and audio is returned when a chunk is finished (no token-level streaming).
