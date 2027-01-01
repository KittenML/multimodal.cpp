# ACE-Step 1.5 benchmarks

[All benchmarks](../benchmarks.md) · [How we measured](../benchmarks.md#how-we-measured) · [Run this model](../models/ace-step.md)

## All results

| Device | Engine | Precision | Clip | Time to finish p50 / p95 | RTF |
|---|---|---|---|---|---|
| Graviton4 CPU | Multimodal.cpp | BF16 | 10 s | 7.67 / 9.67 s | 0.84 |
| Graviton4 CPU | Multimodal.cpp | F16 | 10 s | 14.03 / 15.97 s | 1.47 |
| Graviton4 CPU | Multimodal.cpp | F32 | 10 s | 21.93 / 22.99 s | 2.21 |
| Graviton4 CPU | Multimodal.cpp | Q8_0 | 10 s | 10.54 / 12.49 s | 1.13 |
| iPhone 17 Pro Metal | Multimodal.cpp | Q8_0 | 10 s | 12.02 / 12.71 s | 1.21 |
| Pixel 10 Pro XL CPU | Multimodal.cpp | Q8_0 | 10 s | 38.02 / 38.74 s | 3.75 |
| Pixel 10 Pro XL CPU | Multimodal.cpp | BF16 | 10 s | 49.83 s (one request) | 4.98 |
| Pixel 10 Pro XL CPU | Multimodal.cpp | F16 | 10 s | 51.25 s (one request) | 5.12 |
