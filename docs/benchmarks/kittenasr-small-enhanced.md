# KittenASR Small Enhanced benchmarks

[All benchmarks](../benchmarks.md) · [How we measured](../benchmarks.md#how-we-measured) · [Run this model](../models/kittenasr.md)

![Results of KittenASR Small Enhanced on each device](kittenasr-small-enhanced.png)

## All results

| Device | Setup | Engine | Time to finish | Peak memory | Real-time users |
|---|---|---|---|---|---|
| Ryzen 9 5950X CPU | 16-bit | Multimodal.cpp<br>audio.cpp<br>PyTorch | **3.01 s**<br>5.31 s<br>7.60 s | **1.84 GiB**<br>2.67 GiB<br>2.61 GiB | **2**<br>1<br>1 |
| Ryzen 9 5950X CPU | 8-bit | Multimodal.cpp<br>audio.cpp | **1.84 s**<br>3.87 s | **1.16 GiB**<br>2.15 GiB | – |
| Ryzen 9 5950X CPU | 4-bit | Multimodal.cpp | 1.30 s | 964 MiB | – |
| NVIDIA RTX 4090 | 16-bit | Multimodal.cpp<br>audio.cpp<br>PyTorch | **182 ms**<br>281 ms<br>1.54 s | 2.67 GiB<br>2.64 GiB<br>2.64 GiB | **28**<br>15<br>11 |
| NVIDIA RTX 4090 | 8-bit | Multimodal.cpp<br>audio.cpp | **148 ms**<br>267 ms | **1.98 GiB**<br>2.26 GiB | – |
| NVIDIA RTX 4090 | 4-bit | Multimodal.cpp | 126 ms | 1.76 GiB | – |
| AMD Radeon RX 7900 XTX | 16-bit | Multimodal.cpp<br>audio.cpp<br>PyTorch | **361 ms**<br>542 ms<br>1.00 s | 3.10 GiB<br>2.87 GiB<br>**2.12 GiB** | 14<br>7<br>**17** |
| AMD Radeon RX 7900 XTX | 8-bit | Multimodal.cpp<br>audio.cpp | **339 ms**<br>607 ms | **2.39 GiB**<br>2.52 GiB | – |
| AMD Radeon RX 7900 XTX | 4-bit | Multimodal.cpp | 292 ms | 2.20 GiB | – |
| Apple M6 Mac CPU | 16-bit | Multimodal.cpp<br>audio.cpp<br>PyTorch (32-⁠bit)<br>PyTorch (BF16) | **1.60 s**<br>13.5 s<br>2.36 s<br>12.4 s | **1.80 GiB**<br>2.77 GiB<br>4.52 GiB<br>2.15 GiB | **3**<br>0<br>2<br>0 |
| Apple M6 Mac CPU | 8-bit | Multimodal.cpp<br>audio.cpp | **850 ms**<br>4.70 s | **1.71 GiB**<br>2.68 GiB | – |
| Apple M6 Mac CPU | 4-bit | Multimodal.cpp | 757 ms | 1.26 GiB | – |
| Apple M6 Mac GPU | 16-bit | Multimodal.cpp<br>audio.cpp<br>PyTorch (32-⁠bit) | **788 ms**<br>1.06 s<br>2.81 s | **1.72 GiB**<br>3.20 GiB<br>8.97 GiB | **7**<br>5<br>2 |
| Apple M6 Mac GPU | 8-bit | Multimodal.cpp<br>audio.cpp | **506 ms**<br>759 ms | **1.05 GiB**<br>2.43 GiB | – |
| Apple M6 Mac GPU | 4-bit | Multimodal.cpp | 368 ms | 840 MiB | – |
