# Supertonic 3

[Supertonic 3](https://huggingface.co/Supertone/supertonic-3/tree/3cadd1ee6394adea1bd021217a0e650ede09a323) produces 44.1 kHz mono speech in 31 languages. The F32 model runs on Linux CPU, CUDA and ROCm, Windows CPU, Apple silicon CPU and Metal, Android CPU, and iPhone Metal.

```sh
multimodal pull supertonic-3
multimodal run supertonic-3 'The park is open today.' --voice M1 --language en -o speech.wav
```

The ten preset voices are `M1`–`M5` and `F1`–`F5`. The defaults are eight refinement steps and 1.05× speech speed.

Start [`multimodal serve`](../server.md), then request speech over HTTP.

```sh
curl -fsS http://127.0.0.1:8000/v1/audio/speech \
  -H 'Content-Type: application/json' \
  -d '{"model":"supertonic-3","input":"The park is open today.","voice":"M1","language":"en","speed":1.05,"response_format":"wav"}' \
  -o speech.wav
```

The HTTP `control` object accepts `steps`, `max_chunk_length`, `silence_duration`, and `voice_style`. Set `voice_style` to an exported Supertonic style object with `style_dp` and `style_ttl`.

Support is partial. Saved custom voice presets and the publisher's multi-style batch workflow are pending.

The [BigScience OpenRAIL-M license](https://huggingface.co/Supertone/supertonic-3/blob/3cadd1ee6394adea1bd021217a0e650ede09a323/LICENSE) applies to the weights.
