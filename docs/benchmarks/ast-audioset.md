# AST AudioSet benchmarks

[All benchmarks](../benchmarks.md) · [How we measured](../benchmarks.md#how-we-measured) · [Run this model](../models/ast.md)

![Results of AST AudioSet on each device](ast-audioset.png)

## All results

| Device | Setup | Engine | Time to finish | RTF | Peak memory | Real-time users | Cold start |
|---|---|---|---|---|---|---|---|
| EPYC 9V74 CPU | 32-bit | Multimodal.cpp<br>audio.cpp<br>PyTorch | **381 ms**<br>1.48 s<br>402 ms | –<br>–<br>– | **388 MiB**<br>431 MiB<br>836 MiB | **27**<br>7<br>25 | – |
| EPYC 9575F CPU | 16-bit, F16 | Multimodal.cpp<br>audio.cpp<br>PyTorch | **219 ms**<br>1.42 s<br>1.42 s | –<br>–<br>– | 278 MiB<br>**272 MiB**<br>846 MiB | – | **0.5 s**<br>1.5 s<br>5.5 s |
| EPYC 9575F CPU | 16-bit, BF16 | Multimodal.cpp<br>audio.cpp<br>PyTorch | **154 ms**<br>1.05 s<br>179 ms | –<br>–<br>– | 284 MiB<br>**275 MiB**<br>845 MiB | – | **0.5 s**<br>1.1 s<br>3.4 s |
| NVIDIA RTX 4090 | 32-bit | Multimodal.cpp<br>audio.cpp<br>PyTorch | **7.6 ms**<br>12.8 ms<br>11.0 ms | 0.0014<br>0.0025<br>0.0020 | **770 MiB**<br>828 MiB<br>920 MiB | **2223**<br>930<br>2012 | – |
| NVIDIA RTX 4090 | 16-bit, F16 | Multimodal.cpp<br>audio.cpp<br>PyTorch | **5.8 ms**<br>12.6 ms<br>7.0 ms | 0.0011<br>0.0024<br>0.0013 | **660 MiB**<br>709 MiB<br>699 MiB | **2770**<br>678<br>– | 0.8 s<br>**0.7 s**<br>7.3 s |
| NVIDIA RTX 4090 | 16-bit, BF16 | Multimodal.cpp<br>audio.cpp<br>PyTorch | **6.2 ms**<br>12.7 ms<br>6.9 ms | 0.0012<br>0.0024<br>0.0013 | **661 MiB**<br>677 MiB<br>699 MiB | **2548**<br>703<br>– | 0.8 s<br>0.8 s<br>7.3 s |
| NVIDIA RTX 4090 | 8-bit | Multimodal.cpp<br>audio.cpp<br>PyTorch | **6.5 ms**<br>13.1 ms<br>25.5 ms | 0.0012<br>0.0025<br>0.0050 | **591 MiB**<br>645 MiB<br>653 MiB | **2417**<br>653<br>– | 0.7 s<br>**0.7 s**<br>9.5 s |
| AMD Radeon RX 7900 XTX | 32-bit | Multimodal.cpp<br>audio.cpp<br>PyTorch | **24.7 ms**<br>37.7 ms<br>43.6 ms | –<br>–<br>– | 684 MiB<br>695 MiB<br>862 MiB | **455**<br>290<br>420 | 1.1 s<br>1.2 s<br>6.7 s |
| Galaxy S25 | 32-bit | Multimodal.cpp<br>audio.cpp<br>PyTorch | **1.29 s**<br>2.78 s<br>1.51 s | –<br>–<br>– | **382 MiB**<br>432 MiB<br>916 MiB | 6<br>4<br>6 | **1.1 s**<br>1.5 s<br>3.8 s |
| Galaxy S25 | 16-bit, F16 | Multimodal.cpp<br>audio.cpp<br>PyTorch | **1.40 s**<br>1.82 s<br>11.1 s | 0.23<br>–<br>– | **220 MiB**<br>276 MiB<br>808 MiB | **7**<br>6<br>1 | **1.3 s**<br>1.4 s<br>8.5 s |
| Galaxy S25 | 16-bit, BF16 | Multimodal.cpp<br>audio.cpp<br>PyTorch | **1.39 s**<br>20.0 s<br>4.56 s | 0.23<br>3.4<br>– | **236 MiB**<br>283 MiB<br>814 MiB | **8**<br>0<br>2 | **1.2 s**<br>11.7 s<br>7.8 s |
| Galaxy S25 | 8-bit | Multimodal.cpp<br>audio.cpp<br>PyTorch | **1.27 s**<br>1.96 s<br>1.46 s | –<br>–<br>– | **146 MiB**<br>196 MiB<br>1.10 GiB | 9<br>5<br>9 | **0.9 s**<br>1.4 s<br>3.9 s |
| iPhone 17 Pro | 32-bit | Multimodal.cpp<br>audio.cpp<br>Original ONNX app | **130 ms**<br>172 ms<br>1.27 s | –<br>–<br>– | 409 MiB<br>**386 MiB**<br>572 MiB | – | **1.9 s**<br>2.1 s<br>2.9 s |
| iPhone 17 Pro | 16-bit, F16 | Multimodal.cpp<br>audio.cpp<br>Original ONNX app | 127 ms<br>171 ms<br>**89.9 ms** | –<br>–<br>– | **248 MiB**<br>255 MiB<br>3.30 GiB | **40**<br>29<br>– | **1.8 s**<br>2.0 s<br>– |
| iPhone 17 Pro | 16-bit, BF16 | Multimodal.cpp<br>audio.cpp | **158 ms**<br>198 ms | –<br>– | **246 MiB**<br>255 MiB | **30**<br>20 | 2.4 s<br>2.4 s |
| iPhone 17 Pro | 8-bit | Multimodal.cpp<br>audio.cpp | **129 ms**<br>174 ms | –<br>– | 171 MiB<br>173 MiB | **30**<br>24 | **2.4 s**<br>2.4 s |
| Apple M6 Mac CPU | 32-bit, footprint / resident | Multimodal.cpp<br>audio.cpp<br>PyTorch | 178 ms<br>567 ms<br>**172 ms** | –<br>–<br>– | **73 / 414 MiB**<br>482 / 724 MiB<br>387 / 789 MiB | – | **0.4 s**<br>0.8 s<br>2.2 s |
| Apple M6 Mac CPU | 16-bit, F16, footprint / resident | Multimodal.cpp<br>audio.cpp<br>PyTorch | **487 ms**<br>584 ms<br>– | –<br>–<br>– | **64 / 242 MiB**<br>330 / 592 MiB<br>– | – | **0.6 s**<br>0.8 s<br>– |
| Apple M6 Mac CPU | 8-bit, footprint / resident | Multimodal.cpp<br>audio.cpp | **339 ms**<br>538 ms | –<br>– | **68 / 169 MiB**<br>265 / 510 MiB | – | **0.5 s**<br>0.7 s |
| Apple M6 Mac GPU | 32-bit, footprint / with model files | Multimodal.cpp<br>audio.cpp<br>PyTorch | **52.9 ms**<br>78.5 ms<br>76.0 ms | –<br>–<br>– | **64 / 394 MiB**<br>424 / 424 MiB<br>1.76 / 1.76 GiB | – | **2.3 s**<br>5.6 s<br>3.2 s |
| Apple M6 Mac GPU | 16-bit, F16, footprint / with model files | Multimodal.cpp<br>audio.cpp<br>PyTorch | 50.6 ms<br>75.8 ms<br>**34.9 ms** | –<br>–<br>– | **62 / 229 MiB**<br>269 / 269 MiB<br>769 / 769 MiB | – | **2.3 s**<br>5.6 s<br>3.2 s |
| Apple M6 Mac GPU | 16-bit, BF16, footprint / with model files | Multimodal.cpp<br>audio.cpp<br>PyTorch | 50.1 ms<br>80.2 ms<br>**34.5 ms** | –<br>–<br>– | **60 / 228 MiB**<br>269 / 269 MiB<br>769 / 769 MiB | – | **2.4 s**<br>5.6 s<br>3.1 s |
| Apple M6 Mac GPU | 8-bit, footprint / with model files | Multimodal.cpp<br>audio.cpp | **50.0 ms**<br>77.4 ms | –<br>– | **60 / 151 MiB**<br>205 / 205 MiB | – | **2.2 s**<br>5.6 s |

## M5 fused-path diagnostics

The final M5 diagnostic run used the same 5.875-second input, fresh servers, warm-up requests, and the same request format. The graph-compute values exclude graph construction; full `Model::run()` includes graph construction and planning. Peak RSS was sampled during the warm workload.

| Precision | Fused encoder | Graph compute | Full `Model::run()` | Peak RSS | Real-time users | PyTorch MPS |
|---|---|---:|---:|---:|---:|---:|
| F16 | off | 106 ms | 106 ms | 138 MiB | 32 | 58.6 ms |
| F16 | on | 60 ms | 60 ms | 125 MiB | 64 | 58.6 ms |
| BF16 | off | 112 ms | 112 ms | 139 MiB | 32 | 66.7 ms |
| BF16 | on | 74 ms | 75 ms | 109 MiB | 64 | 66.7 ms |

Per-stage timing for the fused path was approximately: audio decode 0.1 ms, resampling and AST feature extraction 1.4 ms, graph construction/allocation 0.2–0.4 ms, Metal graph compute 60 ms F16 or 74 ms BF16, and logits readback below 0.01 ms. PyTorch's corresponding CPU-side preprocessing was 2.7/3.0 ms decode, 21/27 ms resampling, and 313/620 ms feature extraction for F16/BF16; its synchronized MPS forwards were 58.6/66.7 ms. The fused path dispatches on M5 without an M5-specific kernel implementation.
