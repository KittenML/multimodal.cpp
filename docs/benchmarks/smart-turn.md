# Smart Turn v3.2 benchmarks

[All benchmarks](../benchmarks.md) · [How we measured](../benchmarks.md#how-we-measured) · [Run this model](../models/smart-turn.md)

The F32 tests use authored mono WAVs with the same inputs for each paired comparison. RTF divides total request time by the duration of the input audio.

| Device | Engine and measured build | p50 / p95 | RTF |
| --- | --- | ---: | ---: |
| Intel Xeon Platinum 8488C CPU | Multimodal.cpp `db712f4d`<br>Publisher ONNX Runtime | 137.69 / 141.50 ms<br>67.31 / 77.20 ms | 0.023719<br>0.011891 |
| AWS Graviton4 CPU | Multimodal.cpp `bee1a577` | 471.60 / 473.23 ms | 0.081835 |
| NVIDIA RTX A4000 | Multimodal.cpp `04795ffb`<br>Publisher ONNX Runtime | 19.48 / 21.69 ms<br>14.64 / 16.60 ms | 0.002627<br>0.002261 |
| AMD Radeon RX 9070 XT | Multimodal.cpp `5e4eb21c` | 13.74 / 14.79 ms | 0.002042 |
| Apple M6 CPU | Multimodal.cpp `a89ca35b` | 162.99 / 163.29 ms | 0.028264 |
| Apple M6 Metal with CPU matrix multiplication | Multimodal.cpp `a89ca35b` | 167.35 / 167.89 ms | 0.029039 |
| Samsung Galaxy S25 CPU | Multimodal.cpp `89edcedb` | 55.65 / 72.32 ms | 0.014834 |
| iPhone 16 Pro CPU | Multimodal.cpp `6b65c127` | 99.47 / 105.81 ms | 0.017032 |

Multimodal.cpp matched the paired F32 publisher decisions on Xeon, A4000 and Galaxy S25. The other rows compare decisions against a native F32 reference. These results cover the tested WAVs. Publisher ONNX Runtime was faster in the paired Xeon and A4000 runs. On Apple M6, placing matrix products on the CPU preserved the measured scores within the F32 margin, and CPU-only inference finished faster.

[InferenceKit `6352d43d`](https://github.com/KittenML/inferencekit/commit/6352d43dc5dc3ded6342582dc4bca559d7c1d126)
