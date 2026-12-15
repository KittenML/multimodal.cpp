# MeloTTS Korean development conversion

Partial implementation. The converter produces a local F32 acoustic GGUF for native
runner development. Korean text processing, BERT conditioning, synthesis, and
public CLI and HTTP routes still need implementation.

Use `checkpoint.pth` and `config.json` from the [pinned MyShell checkpoint](https://huggingface.co/myshell-ai/MeloTTS-Korean/tree/0207e5adfc90129a51b6b03d89be6d84360ed323).
The converter requires Python 3.8 or newer and verifies both input digests before reading tensors.

```sh
python3 -B models/melotts/tools/convert_korean.py checkpoint.pth config.json melotts-korean-f32.gguf
sha256sum melotts-korean-f32.gguf
```

Expected SHA-256 `f6df13c44812b2d84b3514846cacc1b1d88eeefeb5a06c905de8d0b313aa46cc`.
The pack keeps 948 F32 tensors and omits the training-only posterior encoder.
The publisher lists MIT terms for the acoustic model. The required
[BERT conditioning checkpoint and tokenizer](https://huggingface.co/kykim/bert-kor-base/tree/1779cc0982ada0216dd6de0dd4e86fb78201926d)
need separate redistribution review.

## Inference coverage to verify

Compare against [MyShell MeloTTS](https://github.com/myshell-ai/MeloTTS/tree/209145371cff8fc3bd60d7be902ea69cbdb7965a)
and the [Korean sherpa-onnx export path](https://github.com/f2janyway/sherpa-onnx-ko-tts/tree/e4ffb82e01e2e464f7a76dcc478f9dc695c4161b).
The peer export takes BERT features as input. Verify the exported checkpoint
digest and conditioning precision before using it as a matched baseline.

| Inference feature | MyShell | Korean sherpa-onnx | Native acceptance check |
| --- | --- | --- | --- |
| Korean text and speaker | KR preset, 44.1 kHz mono | Korean text path and numeric speaker ID | Synthesize the model card sentence through installed CLI and HTTP. Compare text fidelity, pronunciation, pauses and PCM structure against the reference. |
| Speed and sentence handling | Speed control, splitting and scaled silence | Speed and sentence batching | Replay short and multi-sentence text at two speeds and check ordering, full content and durations. |
| Duration and noise | SDP ratio, latent noise and duration noise | Export takes length and noise scales | Run defaults and changed controls with fixed reference seeds. Compare durations and full audio. |
| Audio delivery | Buffered waveform or file with selectable format | Buffered and sentence-group callbacks | Verify files, piped bytes and HTTP completion. For grouped audio verify chunk concatenation, cancellation and reset. |

All inference checks are pending. The development converter has no platform support claims.
