# BS-RoFormer artifact preflight

This is an experimental artifact check. CLI and HTTP source separation are pending.

The check targets the 204,258,848-byte [anvuew FP32 export](https://huggingface.co/chenmozhijin/BSRoformer-GGUF/tree/df802a6773d25ba6ef785ff619daa3e510503168/anvuew/BS-RoFormer).
All 677 storage objects from [anvuew's SDR 12.45 training checkpoint](https://huggingface.co/anvuew/BS-RoFormer/tree/24988f47270cb3529b62c4f3bbb8234f4586de9b)
match FP32 tensor byte digests in the export. The source card declares GPL-3.0.
The converted file's distribution terms and the converter revision used for the upload need review.
No tokenizer is used.

From the repository root, with the shared ggml headers and a built ggml-base
library, set `GGML_INCLUDE`, `GGML_LIB` and `MODEL` to their paths.

```sh
printf '%s  %s\n' 0bb8f352d5d3731b387a85451a8db0bd928e3687f643c087bc301dc07fcb94da "$MODEL" | sha256sum -c &&
g++ -std=c++17 -I"$GGML_INCLUDE" models/bs_roformer/tools/check_anvuew_fp32.cc \
  -L"$GGML_LIB" -Wl,-rpath,"$GGML_LIB" -lggml-base -o check_anvuew_fp32 &&
python3 models/bs_roformer/tools/test_check_anvuew_fp32.py ./check_anvuew_fp32 "$MODEL"
```

## Inference feature coverage

| Feature | BSRoformer.cpp `a7b9625` | audio.cpp `d6b1e19` | Multimodal.cpp |
|---|---|---|---|
| Offline 44.1 kHz mono or stereo WAV to vocal stem | Yes | Yes | Pending |
| Instrumental stem derived from the mixture | | Yes | Pending |
| Configurable overlap | Yes | Yes | Pending |
| Per-run chunk-size override | Yes | | Pending |
| Weight precision selection | FP32, FP16, Q8_0 and Q4/Q5 exports | Native, FP32, FP16, BF16 and Q8_0 storage selection | FP32 artifact preflight |

Publisher CLI arguments are documented in the [pinned CLI source](https://github.com/chenmozhijin/BSRoformer.cpp/blob/a7b9625f0f4146cacf3c46080d1139833cd4d4c2/cli/main.cpp).
The peer's features come from its [pinned documentation](https://github.com/0xShug0/audio.cpp/blob/d6b1e19fcf02f825031b11e610f482010e424bb9/docs/audio_tools.md#bs-roformer).
The peer expects its own package metadata and tensor names. Checkpoint equivalence and inference timing require a peer-format conversion.
