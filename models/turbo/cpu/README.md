# Chatterbox Turbo CPU backend

The CPU backend uses FP32 on x86-64 with AVX2 and FMA. The T3 scheduler forms continuous batches. The render stage runs the two-step meanflow solver and HiFT, then applies Perth marking when enabled.

Build with `MM_MODELS="stub;turbo"`. Prepare the CPU pack with [make_pack.py](tools/make_pack.py). The [CPU CLI](tools/turbo_cli.cc) exercises local synthesis and parity checks.
