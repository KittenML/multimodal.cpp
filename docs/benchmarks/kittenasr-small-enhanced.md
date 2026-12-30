# KittenASR Small Enhanced benchmarks

[All benchmarks](../benchmarks.md) · [How we measured](../benchmarks.md#how-we-measured) · [Run this model](../models/kittenasr.md)

![Results of KittenASR Small Enhanced on each device](kittenasr-small-enhanced.png)

## All results

| Device | Setup | Engine | Time to finish | Peak memory | Real-time users |
|---|---|---|---|---|---|
| Ryzen 9 5950X CPU | 16-bit | Multimodal.cpp<br>audio.cpp<br>llama.cpp<br>PyTorch | 3.01 s<br>5.31 s<br>**2.82 s**<br>7.60 s | **1.84 GiB**<br>2.67 GiB<br>2.97 GiB<br>2.61 GiB | 2<br>1<br>2<br>1 |
| Ryzen 9 5950X CPU | 8-bit | Multimodal.cpp<br>audio.cpp<br>llama.cpp | 1.84 s<br>3.87 s<br>**1.75 s** | **1.16 GiB**<br>2.15 GiB<br>2.30 GiB | – |
| Ryzen 9 5950X CPU | 4-bit | Multimodal.cpp<br>llama.cpp | 1.30 s<br>1.30 s | **964 MiB**<br>2.27 GiB | – |
| NVIDIA RTX 4090 | 16-bit | Multimodal.cpp<br>audio.cpp<br>llama.cpp<br>PyTorch | 182 ms<br>281 ms<br>**166 ms**<br>1.54 s | 2.67 GiB<br>2.64 GiB<br>2.97 GiB<br>2.64 GiB | 28<br>15<br>**32**<br>11 |
| NVIDIA RTX 4090 | 8-bit | Multimodal.cpp<br>audio.cpp<br>llama.cpp | 148 ms<br>267 ms<br>**125 ms** | **1.98 GiB**<br>2.26 GiB<br>2.29 GiB | – |
| NVIDIA RTX 4090 | 4-bit | Multimodal.cpp<br>llama.cpp | 126 ms<br>**105 ms** | **1.76 GiB**<br>2.07 GiB | – |
| AMD Radeon RX 7900 XTX | 16-bit | Multimodal.cpp<br>audio.cpp<br>llama.cpp<br>PyTorch | 361 ms<br>542 ms<br>**285 ms**<br>1.00 s | 3.10 GiB<br>2.87 GiB<br>2.99 GiB<br>**2.12 GiB** | 14<br>7<br>**18**<br>17 |
| AMD Radeon RX 7900 XTX | 8-bit | Multimodal.cpp<br>audio.cpp<br>llama.cpp | 339 ms<br>607 ms<br>**260 ms** | 2.39 GiB<br>2.52 GiB<br>**2.28 GiB** | – |
| AMD Radeon RX 7900 XTX | 4-bit | Multimodal.cpp<br>llama.cpp | 292 ms<br>**209 ms** | 2.20 GiB<br>**2.05 GiB** | – |
| Apple M6 Mac CPU | 16-bit | Multimodal.cpp<br>audio.cpp<br>llama.cpp<br>PyTorch (32-⁠bit)<br>PyTorch (BF16) | **1.60 s**<br>13.5 s<br>17.3 s<br>2.36 s<br>12.4 s | **1.80 GiB**<br>2.77 GiB<br>2.90 GiB<br>4.52 GiB<br>2.15 GiB | **3**<br>0<br>0<br>2<br>0 |
| Apple M6 Mac CPU | 8-bit | Multimodal.cpp<br>audio.cpp<br>llama.cpp | **850 ms**<br>4.70 s<br>1.72 s | **1.71 GiB**<br>2.68 GiB<br>2.79 GiB | – |
| Apple M6 Mac CPU | 4-bit | Multimodal.cpp<br>llama.cpp | **757 ms**<br>1.83 s | **1.26 GiB**<br>2.35 GiB | – |
| Apple M6 Mac GPU | 16-bit | Multimodal.cpp<br>audio.cpp<br>llama.cpp<br>PyTorch (32-⁠bit) | 788 ms<br>1.06 s<br>**657 ms**<br>2.81 s | **1.72 GiB**<br>3.20 GiB<br>2.63 GiB<br>8.97 GiB | 7<br>5<br>**8**<br>2 |
| Apple M6 Mac GPU | 8-bit | Multimodal.cpp<br>audio.cpp<br>llama.cpp | 506 ms<br>759 ms<br>**399 ms** | **1.05 GiB**<br>2.43 GiB<br>1.95 GiB | – |
| Apple M6 Mac GPU | 4-bit | Multimodal.cpp<br>llama.cpp | 368 ms<br>**285 ms** | **840 MiB**<br>1.72 GiB | – |
