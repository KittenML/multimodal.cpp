# Mithi CPU backend

This backend runs Mithi v1 Flash in FP32 on x86-64 with AVX2 and FMA. The native text frontend runs as a helper process. The engine uses a KV cache for writer decoding, a shared decoder weight copy and bounded thread teams per request.

Build with `MM_MODELS="stub;mithi"`. Every backend runs from two published files: the weights, and an archive with the settings and the frontend's `fe_assets/`, `mithi_fe_data/` and `espeak-ng-data/`. [mithi_pack_to_gguf.py](../../../tools/mithi_pack_to_gguf.py) makes both from the publisher's package. The `mithi_cli` target exercises local synthesis.
