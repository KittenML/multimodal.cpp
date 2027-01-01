# Qwen3-TTS 1.7B CustomVoice benchmarks

[All benchmarks](../benchmarks.md) · [How we measured](../benchmarks.md#how-we-measured) · [Run this model](../models/qwen3-tts.md)

![Results of Qwen3-TTS 1.7B CustomVoice on each device, for every engine](qwen3-tts-1-7b-customvoice.png)

## All results

Real-time factor is total processing time divided by total audio duration. Lower is better.

| Device | Setup | Engine | Time to finish | Real-time factor | Peak memory | Real-time users |
|---|---|---|---|---|---|---|
| NVIDIA L4 | 32-bit, Windows | Multimodal.cpp | 4.46 s | 0.617 | 6.98 GiB | – |
| NVIDIA L4 | 16-bit, BF16, Windows | Multimodal.cpp | 2.34 s | 0.365 | 3.92 GiB | – |
| NVIDIA L4 | 8-bit, Windows | Multimodal.cpp | 1.58 s | 0.246 | 2.57 GiB | – |
| NVIDIA L4 | 4-bit, Windows | Multimodal.cpp | 1.35 s | 0.160 | 1.90 GiB | – |
