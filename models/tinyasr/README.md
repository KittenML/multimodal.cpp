# TinyASR

TinyASR speech-to-text on the shared ggml, ported from [the publisher's Rust runtime](https://github.com/dkaraush/tinyasr)
(Apache-2.0, see [NOTICE](NOTICE)). Build with `-DMM_MODELS="stub;tinyasr"` and the shared ggml the
release packages use; the `tinyasr` runner in [packaging/runners.json](../../packaging/runners.json) does both.

| File | Content |
|---|---|
| `convert.py` | publisher model to one GGUF |
| `convert_extras.py` | the publisher's language identification and paragraph models to one GGUF each |
| `audio.*`, `text.*` | filterbank, voice activity detector, casing and punctuation |
| `model.*`, `host.h` | the encoder graph; AVX2/NEON kernels for what ggml's CPU backend does slowly |
| `decode.*` | RNN-T/TDT beam search |
| `engine.*`, `session.cc` | recordings and live streams |
| `context.*` | favours the words of a prompt, a title, a caption or hotwords in the beam search |
| `lid.*` | spoken language identification (tinylid) |
| `paragraphs.*` | line and paragraph breaks (tinypar) |
| `plugin.cc` | the Multimodal.cpp plugin |

Self-check without a model file: `ctest -R tinyasr`.

## Other language packs

The catalog serves the English/Russian/Ukrainian pack. The other packs of
[TelegramMessenger/TinyASR](https://huggingface.co/TelegramMessenger/TinyASR) convert the same way (revision
`0b8ad96c026b90e3d47e20fa2b3d7b0c87a68239`). `int4` reads the publisher's `.tzf` pack
([GitHub](https://github.com/dkaraush/tinyasr) `models/`, gunzipped); `f32`, `f16`, `bf16`, `q8_0` and `q4_k` read a
folder of `checkpoints/float32/`. `--vad` is the publisher's `silero_vad.onnx` (same `models/` folder). Needs Python with
`numpy`, `safetensors`, `gguf` and `onnx`; the types other than `f32` and `int4` also need `libggml-base` of a ggml
build (`--ggml`).

```sh
python3 models/tinyasr/convert.py ko.tzf tinyasr-ko-int4.gguf --type int4 --vad silero_vad.onnx
python3 models/tinyasr/convert.py checkpoints/float32/ko tinyasr-ko-f32.gguf --type f32 --vad silero_vad.onnx
```

Serve a converted file with a server config and `multimodal-server --config tinyasr.json`:

```json
{"models": [{"name": "tinyasr", "backend": "multimodal", "pack": "/models/tinyasr-ko-int4.gguf"}]}
```

A float32 checkpoint is not always as accurate as the INT4 pack: the publisher's packs are the rounded weights the models
were trained to run with. On 40 Korean sentences the Korean `f32` file made 14.5% word errors, the `int4` file 11.6%.

## Language identification and paragraphs

The catalog's files come with `tinyasr-lid.gguf` and `tinyasr-paragraphs.gguf`, converted from the publisher's
`tinylid.bin` and `tinypar.tpar` (GitHub `models/`, gunzipped):

```sh
R=0b8ad96c026b90e3d47e20fa2b3d7b0c87a68239
python3 models/tinyasr/convert_extras.py tinylid.bin tinyasr-lid.gguf --revision $R
python3 models/tinyasr/convert_extras.py tinypar.tpar tinyasr-paragraphs.gguf --revision $R
```

A server config of your own names them, or goes without them:

```json
{"models": [{"name": "tinyasr", "backend": "multimodal", "pack": "/models/tinyasr-en-ru-uk-int4.gguf",
             "options": {"lid": "/models/tinyasr-lid.gguf", "paragraphs": "/models/tinyasr-paragraphs.gguf"}}]}
```
