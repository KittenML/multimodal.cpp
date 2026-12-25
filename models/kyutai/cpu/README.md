# Kyutai CPU backend

This backend runs Kyutai TTS 1.6B and the Mimi codec on x86-64 with AVX2 and FMA, and on arm64 with NEON (the Android package). The language model memory-maps BF16 weights and widens them to FP32 in registers. Request-local sampling uses a seeded generator.

Build with `MM_MODELS="stub;kyutai"` and `MM_GPU=OFF`. [export_pack.py](tools/export_pack.py) builds the CPU pack, including Mimi codebooks and precomputed cross-attention key/value tensors for the selected voices.
