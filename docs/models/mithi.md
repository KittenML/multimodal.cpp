# Mithi V1 Flash text-to-speech

## Run it

Mithi uses a Python text frontend on desktop. On Android the frontend is native and comes with the package. On both, follow the instructions from `pull` to prepare the model pack on a computer.

On Windows, first install the current [Microsoft Visual C++ x64 Redistributable](https://aka.ms/vs/17/release/vc_redist.x64.exe). With an older one, preparing the pack and running Mithi fail.

```sh
multimodal pull mithi
```

Start [`multimodal serve`](../server.md) for the HTTP examples.

### Text to speech

Send text to generate a WAV.

```sh
multimodal run mithi 'Hello from Mithi.' -o speech.wav
```

```sh
curl -fsS http://127.0.0.1:8000/v1/audio/speech \
  -H 'Content-Type: application/json' \
  -d '{"model":"mithi","input":"Hello from Mithi.","response_format":"wav"}' \
  -o speech.wav
```

### Preset voices

The desktop packs offer `charvi` and `satvik`.

```sh
multimodal run mithi 'Hello from Mithi.' --voice satvik -o speech.wav
```

```sh
curl -fsS http://127.0.0.1:8000/v1/audio/speech \
  -H 'Content-Type: application/json' \
  -d '{"model":"mithi","input":"Hello from Mithi.","voice":"satvik","response_format":"wav"}' \
  -o speech.wav
```

### Languages

Set the language to match the text. The Linux CPU pack accepts English and Hindi.

```sh
multimodal run mithi 'नमस्ते, आप कैसे हैं? आज मौसम बहुत अच्छा है। चलिए बाहर चलते हैं।' --voice charvi --language hi -o hindi.wav
```

```sh
curl -fsS http://127.0.0.1:8000/v1/audio/speech \
  -H 'Content-Type: application/json' \
  -d '{"model":"mithi","input":"नमस्ते, आप कैसे हैं? आज मौसम बहुत अच्छा है। चलिए बाहर चलते हैं।","voice":"charvi","language":"hi","response_format":"wav"}' \
  -o hindi.wav
```

### Long text

On Linux CPU the text frontend splits long input into shorter pieces and joins their audio in a WAV. Save the text to read as `passage.txt`.

```sh
multimodal run mithi passage.txt -o long.wav
```

The HTTP example uses `jq`.

```sh
jq -Rs '{"model":"mithi","input":.,"response_format":"wav"}' < passage.txt \
  | curl -fsS http://127.0.0.1:8000/v1/audio/speech \
    -H 'Content-Type: application/json' --data-binary @- -o long.wav
```

## Precision and memory

The pack uses `f32`. Peak memory depends on the backend and text length.

On Android the text front end does not yet spell out times, dates, money, percentages, ordinals, fractions, web addresses or e-mail addresses: write them as words.
