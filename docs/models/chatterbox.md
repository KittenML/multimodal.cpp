# Chatterbox and Chatterbox Multilingual

[Chatterbox](https://huggingface.co/ResembleAI/chatterbox) turns English text into 24 kHz speech with its built-in voice or a cloned one. `chatterbox-multilingual` (the V3 weights) speaks 23 languages. Audio carries the publisher's Perth watermark.

[Chatterbox benchmarks](../benchmarks/chatterbox.md) · [Chatterbox Multilingual benchmarks](../benchmarks/chatterbox-multilingual.md)

Support is partial: no voice conversion and no token-level streaming yet.

## Run it

Pull the model, then start [`multimodal serve`](../server.md) in another terminal for the HTTP examples.

```sh
multimodal pull chatterbox
multimodal serve
```

### Text to speech

A long text is read in parts of at most 300 characters.

```sh
multimodal run chatterbox 'Hello there.' -o speech.wav
```

```sh
curl -fsS http://127.0.0.1:8000/v1/audio/speech \
  -H 'Content-Type: application/json' \
  -d '{"model":"chatterbox","input":"Hello there.","response_format":"wav"}' \
  -o speech.wav
```

### Voice cloning

Save a PCM WAV of the voice, 0.5 to 60 seconds long, as `reference.wav`. The first 10 seconds drive the speech; no transcript is needed.

```sh
multimodal run chatterbox 'Hello there.' --in ref_audio=reference.wav -o clone.wav
```

```sh
printf '{"model":"chatterbox","input":"Hello there.","response_format":"wav","reference_audio_b64":"%s"}' \
  "$(base64 < reference.wav | tr -d '\n')" |
  curl -fsS http://127.0.0.1:8000/v1/audio/speech \
    -H 'Content-Type: application/json' --data-binary @- -o clone.wav
```

### Languages

```sh
multimodal pull chatterbox-multilingual
multimodal run chatterbox-multilingual 'Bonjour à tous.' --language fr -o speech.wav
```

```sh
curl -fsS http://127.0.0.1:8000/v1/audio/speech \
  -H 'Content-Type: application/json' \
  -d '{"model":"chatterbox-multilingual","input":"Bonjour à tous.","language":"fr","response_format":"wav"}' \
  -o speech.wav
```

`ar`, `da`, `de`, `el`, `en`, `es`, `fi`, `fr`, `he`, `hi`, `it`, `ja`, `ko`, `ms`, `nl`, `no`, `pl`, `pt`, `ru`, `sv`, `sw`, `tr` and `zh`. The default is `en`. Japanese must be written in kana: text with kanji is refused.

Chinese also needs the publisher's word segmenter, 56 MB. `run` fetches it with the first Chinese request; before `serve`, or offline, get it with `multimodal pull chatterbox-multilingual --set language=zh`.

### Settings

```sh
multimodal run chatterbox 'Hello there.' --set exaggeration=0.7 --set cfg_weight=0.3 --seed 1 -o speech.wav
```

```sh
curl -fsS http://127.0.0.1:8000/v1/audio/speech \
  -H 'Content-Type: application/json' \
  -d '{"model":"chatterbox","input":"Hello there.","cfg_scale":0.3,"temperature":0.6,"seed":1,"response_format":"wav"}' \
  -o speech.wav
```

| Setting | Default | Meaning |
|---|---:|---|
| `exaggeration` | 0.5 | How strongly emotion is acted. |
| `cfg_weight` (HTTP `cfg_scale`) | 0.5 | Classifier-free guidance; 0 turns it off. |
| `temperature` | 0.8 | 0 always takes the most likely token. |
| `top_p` | 1.0 | Nucleus sampling. |
| `min_p` | 0.05 | Drops tokens far less likely than the best one. |
| `repetition_penalty` | 1.2 | Penalises tokens already spoken. |
| `max_new_tokens` | 1000 | Upper bound on speech tokens (40 ms each) for each part of a long text. |
| `seed` | random | Fixes the draw. |

## Precisions and memory

`f32` is the default on CPU, NVIDIA and AMD; `q8_0` is the default on a Mac GPU. `f16`, `bf16` and `q8_0` are also offered, as in `multimodal run chatterbox:f16` (`bf16` not on a Mac GPU). On an NVIDIA GPU, a short request uses about 3.9 GB of memory with `f32`, 2.3 GB with `f16` or `bf16` and 1.6 GB with `q8_0`; a long reply uses up to 0.5 GB more.
