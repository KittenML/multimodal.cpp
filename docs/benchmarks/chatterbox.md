# Chatterbox benchmarks

[All benchmarks](../benchmarks.md) · [How we measured](../benchmarks.md#how-we-measured) · [Run this model](../models/chatterbox.md)

![Results of Chatterbox on each device](chatterbox.png)

## All results

| Device | Setup | Engine | Time to finish | Peak memory | Real-time users | Cold start |
|---|---|---|---|---|---|---|
| NVIDIA RTX 4090 | 32-bit | Multimodal.cpp<br>audio.cpp<br>PyTorch | **739 ms**<br>1.09 s<br>3.78 s | **3.64 GiB**<br>4.95 GiB<br>3.93 GiB | **4**<br>2<br>1 | **2.5 s**<br>7.1 s<br>27.5 s |
| NVIDIA RTX 4090 | 16-bit, BF16 | Multimodal.cpp<br>audio.cpp | **568 ms**<br>890 ms | **2.11 GiB**<br>3.50 GiB | **5**<br>3 | **1.9 s**<br>12.3 s |
| NVIDIA RTX 4090 | 16-bit, FP16 | Multimodal.cpp<br>audio.cpp | **566 ms**<br>942 ms | **2.12 GiB**<br>3.78 GiB | **5**<br>3 | **2.0 s**<br>5.2 s |
| NVIDIA RTX 4090 | 8-bit | Multimodal.cpp<br>audio.cpp | **495 ms**<br>875 ms | **1.48 GiB**<br>3.27 GiB | **5**<br>3 | **1.7 s**<br>4.1 s |
| AMD Radeon RX 9070 XT | 32-bit | Multimodal.cpp<br>audio.cpp<br>PyTorch | **1.83 s**<br>2.50 s<br>3.70 s | **3.45 GiB**<br>4.86 GiB<br>5.61 GiB | 1<br>1<br>1 | **3.0 s**<br>6.1 s<br>15.1 s |
| AMD Radeon RX 9070 XT | 16-bit, BF16 | Multimodal.cpp<br>audio.cpp | **1.04 s**<br>1.81 s, broken: 4 of 24 clips were silent | **1.95 GiB**<br>3.53 GiB | **2**<br>1 | **2.4 s**<br>8.6 s |
| AMD Radeon RX 9070 XT | 16-bit, FP16 | Multimodal.cpp<br>audio.cpp | **1.06 s**<br>1.76 s, broken: 3 of 18 clips were silent; 6 of 24 requests got no audio | **1.95 GiB**<br>3.49 GiB | **2**<br>0 | **2.3 s**<br>4.3 s |
| AMD Radeon RX 9070 XT | 8-bit | Multimodal.cpp<br>audio.cpp | **967 ms**<br>1.62 s | **1.29 GiB**<br>3.08 GiB | **3**<br>1 | **2.2 s**<br>4.0 s |
| EPYC 9R14 CPU, 16 cores | 32-bit | Multimodal.cpp<br>audio.cpp<br>PyTorch | **9.06 s**<br>19.3 s<br>13.6 s | **3.26 GiB**<br>5.38 GiB<br>6.72 GiB | 0<br>0<br>0 | **9.6 s**<br>43.1 s<br>25.4 s |
| EPYC 9R14 CPU, 16 cores | 16-bit, BF16 | Multimodal.cpp<br>audio.cpp | 6.85 s<br>NOT RUN: `ggml-cpu/ops.cpp:6508: fatal error` | 1.74 GiB<br>– | 0<br>– | 6.4 s<br>– |
| EPYC 9R14 CPU, 16 cores | 16-bit, FP16 | Multimodal.cpp<br>audio.cpp | **7.06 s**<br>18.1 s | **1.73 GiB**<br>3.89 GiB | 0<br>0 | **6.5 s**<br>20.2 s |
| EPYC 9R14 CPU, 16 cores | 8-bit | Multimodal.cpp<br>audio.cpp | **5.70 s**<br>14.6 s | **1.06 GiB**<br>3.37 GiB | 0<br>0 | **4.9 s**<br>14.6 s |
| M6 Mac GPU | 32-bit, footprint / resident | Multimodal.cpp<br>audio.cpp<br>PyTorch | **3.06 s**<br>4.00 s<br>13.4 s | **148 / 150 MiB, plus 2.98 GiB weights**<br>4.12 / 6.27 GiB<br>16.9 / 4.92 GiB | –<br>–<br>0 | – |
| M6 Mac GPU | 16-bit, FP16, footprint / resident | Multimodal.cpp<br>audio.cpp | **2.06 s**<br>2.92 s | **141 / 138 MiB, plus 1.50 GiB weights**<br>2.78 / 3.42 GiB | 1<br>1 | – |
| M6 Mac GPU | 8-bit, footprint / resident | Multimodal.cpp<br>audio.cpp | **1.59 s**<br>2.58 s | **138 / 135 MiB, plus 852 MiB weights**<br>2.18 / 2.18 GiB | 1<br>1 | – |
| M6 Mac CPU | 32-bit, footprint / resident | Multimodal.cpp<br>audio.cpp<br>PyTorch | **8.92 s**<br>15.0 s<br>11.9 s | **298 MiB / 3.22 GiB**<br>4.70 / 6.27 GiB<br>4.46 / 6.48 GiB | –<br>–<br>0 | – |
| M6 Mac CPU | 16-bit, FP16, footprint / resident | Multimodal.cpp<br>audio.cpp | **8.55 s**<br>10.5 s | **246 MiB / 1.72 GiB**<br>3.37 / 3.42 GiB | 0<br>0 | – |
| M6 Mac CPU | 8-bit, footprint / resident | Multimodal.cpp<br>audio.cpp | **6.30 s**<br>8.94 s | **231 MiB / 1.05 GiB**<br>2.75 / 2.77 GiB | 0<br>0 | – |
| iPhone 17 Pro | 8-bit, footprint / resident | Multimodal.cpp<br>audio.cpp | **3.08 s**<br>4.67 s | **132 / 140 MiB, plus 852 MiB weights**<br>2.46 / 2.47 GiB | – | **3.4 s**<br>14.4 s |
| iPhone 17 Pro CPU | 8-bit, footprint / resident | Multimodal.cpp<br>audio.cpp | 21.7 s<br>21.3 s | **188 MiB / 1.02 GiB**<br>2.74 / 2.90 GiB | – | 16.6 s<br>**14.0 s** |
| Galaxy S25 | 8-bit | Multimodal.cpp<br>audio.cpp | 27.8 s<br>27.9 s | **1.03 GiB**<br>2.34 GiB | – | **17.1 s**<br>19.2 s |

Rows marked footprint / resident give the system's own peak for the engine's process both ways: physical footprint, which leaves out mapped model files, and resident memory. On the Apple GPU Multimodal.cpp reads its weights straight from the file, which neither figure counts, so the size of the weights is shown beside them and added when comparing. A memory figure is bold only when it is lower both ways, and the chart shows the less favourable of the two.
