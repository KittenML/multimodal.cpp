# KittenASR Medium Enhanced benchmarks

[All benchmarks](../benchmarks.md) · [How we measured](../benchmarks.md#how-we-measured) · [Run this model](../models/kittenasr.md)

![Results of KittenASR Medium Enhanced on each device](kittenasr-medium-enhanced.png)

## All results

| Device | Setup | Engine | Time to finish | Peak memory | Real-time users |
|---|---|---|---|---|---|
| Ryzen 9 5950X CPU | 16-bit | Multimodal.cpp<br>audio.cpp<br>PyTorch | **8.18 s**<br>10.9 s<br>14.4 s | **4.19 GiB**<br>5.02 GiB<br>4.94 GiB | **1**<br>0<br>0 |
| Ryzen 9 5950X CPU | 8-bit | Multimodal.cpp<br>audio.cpp | **4.47 s**<br>6.67 s | **2.42 GiB**<br>3.52 GiB | – |
| Ryzen 9 5950X CPU | 4-bit | Multimodal.cpp | 3.01 s | 1.75 GiB | – |
| NVIDIA RTX 4090 | 16-bit | Multimodal.cpp<br>audio.cpp<br>PyTorch | **378 ms**<br>442 ms<br>1.51 s | 5.03 GiB<br>4.99 GiB<br>4.96 GiB | **14**<br>10<br>11 |
| NVIDIA RTX 4090 | 8-bit | Multimodal.cpp<br>audio.cpp | **236 ms**<br>345 ms | **3.25 GiB**<br>3.62 GiB | – |
| NVIDIA RTX 4090 | 4-bit | Multimodal.cpp | 184 ms | 2.57 GiB | – |
| AMD Radeon RX 7900 XTX | 16-bit | Multimodal.cpp<br>audio.cpp<br>PyTorch | **602 ms**<br>737 ms<br>1.43 s | 5.47 GiB<br>5.23 GiB<br>**4.48 GiB** | 9<br>6<br>9 |
| AMD Radeon RX 7900 XTX | 8-bit | Multimodal.cpp<br>audio.cpp | **438 ms**<br>663 ms | **3.66 GiB**<br>3.88 GiB | – |
| AMD Radeon RX 7900 XTX | 4-bit | Multimodal.cpp | 367 ms | 3.04 GiB | – |
| Apple M6 Mac CPU | 16-bit | Multimodal.cpp<br>audio.cpp<br>PyTorch (32-⁠bit)<br>PyTorch (BF16) | **4.30 s**<br>34.9 s<br>5.24 s<br>19.7 s | **4.16 GiB**<br>5.12 GiB<br>9.55 GiB<br>4.50 GiB | **2**<br>0<br>1<br>0 |
| Apple M6 Mac CPU | 8-bit | Multimodal.cpp<br>audio.cpp | **1.90 s**<br>7.63 s | **4.08 GiB**<br>5.02 GiB | – |
| Apple M6 Mac CPU | 4-bit | Multimodal.cpp | 1.73 s | 2.73 GiB | – |
| Apple M6 Mac GPU | 16-bit | Multimodal.cpp<br>audio.cpp<br>PyTorch (32-⁠bit) | **2.05 s**<br>2.11 s<br>5.44 s | **4.08 GiB**<br>6.79 GiB<br>13.5 GiB | 3<br>3<br>1 |
| Apple M6 Mac GPU | 8-bit | Multimodal.cpp<br>audio.cpp | **1.20 s**<br>1.36 s | **2.30 GiB**<br>4.70 GiB | – |
| Apple M6 Mac GPU | 4-bit | Multimodal.cpp | 814 ms | 1.62 GiB | – |
