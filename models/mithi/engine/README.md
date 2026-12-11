# Mithi CPU backend

This backend runs Mithi v1 Flash in FP32 on x86-64 with AVX2 and FMA. The native text frontend runs as a helper process. The engine uses a KV cache for writer decoding, a shared decoder weight copy and bounded thread teams per request.

Build with `MM_MODELS="stub;mithi"`. [export_mithi_pack.py](tools/export_mithi_pack.py) converts the publisher assets for the CPU backend. The frontend finds the original assets in the pack's `assets/` directory or at the path provided in the `assets` model option. The `mithi_cli` target exercises local synthesis.
