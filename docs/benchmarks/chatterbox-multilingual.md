# Chatterbox Multilingual benchmarks

[All benchmarks](../benchmarks.md) · [How we measured](../benchmarks.md#how-we-measured) · [Run this model](../models/chatterbox.md)

![Results of Chatterbox Multilingual on each device](chatterbox-multilingual.png)

## All results

| Device | Setup | Engine | Time to finish | Peak memory | Real-time users | Cold start |
|---|---|---|---|---|---|---|
| NVIDIA RTX 4090 | 32-bit | Multimodal.cpp<br>audio.cpp<br>PyTorch | **744 ms**<br>1.11 s<br>3.85 s | **3.66 GiB**<br>5.07 GiB<br>3.93 GiB | **4**<br>3<br>1 | **3.5 s**<br>7.3 s<br>28.1 s |
| NVIDIA RTX 4090 | 16-bit, BF16 | Multimodal.cpp<br>audio.cpp | **559 ms**<br>970 ms | **2.15 GiB**<br>3.69 GiB | **6**<br>3 | **3.1 s**<br>12.5 s |
| NVIDIA RTX 4090 | 16-bit, FP16 | Multimodal.cpp<br>audio.cpp | **570 ms**<br>943 ms | **2.12 GiB**<br>3.76 GiB | **5**<br>3 | **3.1 s**<br>5.2 s |
| NVIDIA RTX 4090 | 8-bit | Multimodal.cpp<br>audio.cpp | **510 ms**<br>931 ms | **1.49 GiB**<br>3.51 GiB | **6**<br>2 | **2.8 s**<br>4.2 s |
| AMD Radeon RX 9070 XT | 32-bit | Multimodal.cpp<br>audio.cpp<br>PyTorch | **1.83 s**<br>2.63 s<br>3.66 s | **3.45 GiB**<br>5.02 GiB<br>5.73 GiB | 1<br>1<br>1 | **3.7 s**<br>6.5 s<br>17.3 s |
| AMD Radeon RX 9070 XT | 16-bit, BF16 | Multimodal.cpp<br>audio.cpp | **1.08 s**<br>1.83 s | **1.96 GiB**<br>3.62 GiB | **3**<br>2 | **2.7 s**<br>8.4 s |
| AMD Radeon RX 9070 XT | 16-bit, FP16 | Multimodal.cpp<br>audio.cpp | **1.10 s**<br>1.90 s, broken: 2 of 18 clips were silent; 6 of 24 requests got no audio | **1.96 GiB**<br>3.80 GiB | **3**<br>0 | **2.7 s**<br>5.7 s |
| AMD Radeon RX 9070 XT | 8-bit | Multimodal.cpp<br>audio.cpp | **955 ms**<br>1.67 s | **1.30 GiB**<br>3.20 GiB | **3**<br>2 | **2.5 s**<br>4.0 s |
| EPYC 9R14 CPU, 16 cores | 32-bit | Multimodal.cpp<br>audio.cpp<br>PyTorch | **9.15 s**<br>20.4 s<br>13.4 s | **3.30 GiB**<br>5.28 GiB<br>6.79 GiB | 0<br>0<br>0 | **10.4 s**<br>44.4 s<br>27.7 s |
| EPYC 9R14 CPU, 16 cores | 16-bit, BF16 | Multimodal.cpp<br>audio.cpp | 7.15 s<br>NOT RUN: `ggml-cpu/ops.cpp:6508: fatal error` | 1.76 GiB<br>– | 0<br>– | 7.3 s<br>– |
| EPYC 9R14 CPU, 16 cores | 16-bit, FP16 | Multimodal.cpp<br>audio.cpp | **7.01 s**<br>18.6 s | **1.74 GiB**<br>4.37 GiB | 0<br>0 | **7.3 s**<br>20.8 s |
| EPYC 9R14 CPU, 16 cores | 8-bit | Multimodal.cpp<br>audio.cpp | **5.96 s**<br>15.6 s | **1.08 GiB**<br>3.62 GiB | 0<br>0 | **5.4 s**<br>15.6 s |
| M6 Mac GPU | 32-bit, footprint / resident | Multimodal.cpp<br>audio.cpp<br>PyTorch | **3.10 s**<br>4.06 s<br>21.8 s | **141 / 141 MiB, plus 2.99 GiB weights**<br>4.16 / 6.30 GiB<br>18.1 / 4.90 GiB | –<br>–<br>0 | – |
| M6 Mac GPU | 16-bit, FP16, footprint / resident | Multimodal.cpp<br>audio.cpp | **2.04 s**<br>3.06 s | **139 / 136 MiB, plus 1.50 GiB weights**<br>2.83 / 3.44 GiB | 1<br>1 | – |
| M6 Mac GPU | 8-bit, footprint / resident | Multimodal.cpp<br>audio.cpp | **1.60 s**<br>2.64 s | **139 / 136 MiB, plus 856 MiB weights**<br>2.21 / 2.21 GiB | **2**<br>1 | – |
| M6 Mac CPU | 32-bit, footprint / resident | Multimodal.cpp<br>audio.cpp<br>PyTorch | **9.01 s**<br>15.6 s<br>12.3 s | **311 MiB / 3.24 GiB**<br>4.85 / 6.30 GiB<br>5.07 / 6.70 GiB | –<br>–<br>0 | – |
| M6 Mac CPU | 16-bit, FP16, footprint / resident | Multimodal.cpp<br>audio.cpp | **8.66 s**<br>11.1 s | **249 MiB / 1.71 GiB**<br>3.51 / 3.53 GiB | 0<br>0 | – |
| M6 Mac CPU | 8-bit, footprint / resident | Multimodal.cpp<br>audio.cpp | **6.39 s**<br>9.10 s | **225 MiB / 1.05 GiB**<br>2.93 / 2.95 GiB | 0<br>0 | – |
| iPhone 17 Pro | 8-bit, footprint / resident | Multimodal.cpp<br>audio.cpp | **3.07 s**<br>5.91 s | **138 / 146 MiB, plus 856 MiB weights**<br>2.53 / 2.55 GiB | – | **4.1 s**<br>7.7 s |
| iPhone 17 Pro CPU | 8-bit, footprint / resident | Multimodal.cpp<br>audio.cpp | **24.7 s**<br>26.6 s | **205 MiB / 1.03 GiB**<br>2.91 / 3.05 GiB | – | 19.5 s<br>**18.5 s** |
| Galaxy S25 | 8-bit | Multimodal.cpp<br>audio.cpp | **28.2 s**<br>29.0 s | **1.03 GiB**<br>2.52 GiB | – | **17.8 s**<br>21.7 s |

Rows marked footprint / resident give the system's own peak for the engine's process both ways: physical footprint, which leaves out mapped model files, and resident memory. On the Apple GPU Multimodal.cpp reads its weights straight from the file, which neither figure counts, so the size of the weights is shown beside them and added when comparing. A memory figure is bold only when it is lower both ways, and the chart shows the less favourable of the two.
