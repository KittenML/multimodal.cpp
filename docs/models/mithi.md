# Mithi V1 Flash text-to-speech

## Run it

On Windows, first install the current [Microsoft Visual C++ x64 Redistributable](https://aka.ms/vs/17/release/vc_redist.x64.exe). With an older one, Mithi does not run.

Pull the model, then start [`multimodal serve`](../server.md) in another terminal for the HTTP examples.

```sh
multimodal pull mithi
multimodal serve
```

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

Choose `charvi` or `satvik`.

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

Set the language to match the text: `en` (English), `hi` (Hindi), `bn` (Bengali), `gu` (Gujarati), `kn` (Kannada), `ml` (Malayalam), `mr` (Marathi), `or` (Odia), `pa` (Punjabi), `ta` (Tamil) or `te` (Telugu).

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

Long text is spoken in pieces and joined in one WAV. Save the text as `passage.txt`. The HTTP example uses `jq`.

```sh
multimodal run mithi passage.txt -o long.wav
```

```sh
jq -Rs '{"model":"mithi","input":.,"response_format":"wav"}' < passage.txt \
  | curl -fsS http://127.0.0.1:8000/v1/audio/speech \
    -H 'Content-Type: application/json' --data-binary @- -o long.wav
```

## Precision and memory

The pack uses `f32` and takes about 1.8 GB on a CPU. It picks its own cores, so `--threads` does not change its speed.

The weights are Apache-2.0. [Licences](../licences.md)
