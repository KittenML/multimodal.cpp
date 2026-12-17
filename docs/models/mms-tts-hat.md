# Haitian Creole MMS-TTS

Local FP32 conversion is available for the [pinned Meta checkpoint](https://huggingface.co/facebook/mms-tts-hat/tree/0ea3b8deddbce7014e3b830517c36b538c33df12). Model weights are CC BY-NC 4.0. This guide shows how to create a local FP32 GGUF.

From a source checkout with Python 3.11 or later, download `model.safetensors`, `config.json`, `tokenizer_config.json`, `special_tokens_map.json` and `vocab.json` from that revision into a directory named `mms-tts-hat`. Run

```sh
python3 tools/convert_mms_tts_hat_gguf.py mms-tts-hat mms-tts-hat-f32.gguf
```
