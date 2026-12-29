# Mithi CPU backend

This backend runs Mithi v1 Flash in FP32 on x86-64 with AVX2 and FMA. The native text frontend runs as a helper process. The engine uses a KV cache for writer decoding, a shared decoder weight copy and bounded thread teams per request.

Build with `MM_MODELS="stub;mithi"`. [export_mithi_pack.py](tools/export_mithi_pack.py) converts the publisher assets for the CPU backend. The frontend reads the pack's `fe_assets/`, `mithi_fe_data/` and `espeak-ng-data/`, which `tools/get_model.py mithi` writes. The `mithi_cli` target exercises local synthesis.
