# KittenASR Tiny benchmarks

[All benchmarks](../benchmarks.md) · [How we measured](../benchmarks.md#how-we-measured) · [Run this model](../models/kittenasr.md)

![Results of KittenASR Tiny on each device](kittenasr-tiny.png)

## All results

| Device | Setup | Engine | Time to finish | RTF | Peak memory | Real-time users |
|---|---|---|---|---|---|---|
| Ryzen 9 5950X CPU | 16-bit | Multimodal.cpp<br>audio.cpp<br>PyTorch | **1.06 s**<br>2.37 s<br>3.36 s | –<br>–<br>– | **1.24 GiB**<br>1.98 GiB<br>1.84 GiB | **4**<br>3<br>2 |
| Ryzen 9 5950X CPU | 8-bit | Multimodal.cpp<br>audio.cpp | **738 ms**<br>1.88 s | –<br>– | **859 MiB**<br>1.66 GiB | – |
| Ryzen 9 5950X CPU | 4-bit | Multimodal.cpp | 607 ms | – | 712 MiB | – |
| NVIDIA RTX 4090 | 16-bit | Multimodal.cpp<br>audio.cpp<br>PyTorch | **80.3 ms**<br>152 ms<br>853 ms | –<br>–<br>– | **1.76 GiB**<br>1.94 GiB<br>2.26 GiB | **59**<br>24<br>22 |
| NVIDIA RTX 4090 | 8-bit | Multimodal.cpp<br>audio.cpp | **76.8 ms**<br>154 ms | –<br>– | **1.41 GiB**<br>1.74 GiB | – |
| NVIDIA RTX 4090 | 4-bit | Multimodal.cpp | 74.6 ms | – | 1.30 GiB | – |
| AMD Radeon RX 7900 XTX | 16-bit | Multimodal.cpp<br>audio.cpp<br>PyTorch | **182 ms**<br>350 ms<br>727 ms | –<br>–<br>– | 2.08 GiB<br>2.06 GiB<br>**1.69 GiB** | 25<br>11<br>**28** |
| AMD Radeon RX 7900 XTX | 8-bit | Multimodal.cpp<br>audio.cpp | **189 ms**<br>396 ms | –<br>– | **1.71 GiB**<br>1.89 GiB | – |
| AMD Radeon RX 7900 XTX | 4-bit | Multimodal.cpp | 169 ms | – | 1.62 GiB | – |
| Galaxy S25 | 8-bit | Multimodal.cpp<br>audio.cpp | **1.01 s**<br>7.33 s | 0.073<br>0.54 | **823 MiB**<br>1.47 GiB | – |
| Apple M6 Mac CPU | 16-bit | Multimodal.cpp<br>audio.cpp<br>PyTorch (32-⁠bit)<br>PyTorch (BF16) | **674 ms**<br>5.83 s<br>919 ms<br>6.07 s | –<br>–<br>–<br>– | **1.21 GiB**<br>2.02 GiB<br>3.27 GiB<br>1.45 GiB | 7<br>1<br>7<br>1 |
| Apple M6 Mac CPU | 8-bit | Multimodal.cpp<br>audio.cpp | **382 ms**<br>2.38 s | –<br>– | **1.02 GiB**<br>1.81 GiB | – |
| Apple M6 Mac CPU | 4-bit | Multimodal.cpp | 392 ms | – | 794 MiB | – |
| Apple M6 Mac GPU | 16-bit | Multimodal.cpp<br>audio.cpp<br>PyTorch (32-⁠bit) | **280 ms**<br>421 ms<br>1.23 s | –<br>–<br>– | **1.12 GiB**<br>1.90 GiB<br>7.48 GiB | **16**<br>11<br>2 |
| Apple M6 Mac GPU | 8-bit | Multimodal.cpp<br>audio.cpp | **191 ms**<br>344 ms | –<br>– | **735 MiB**<br>1.56 GiB | – |
| Apple M6 Mac GPU | 4-bit | Multimodal.cpp | 159 ms | – | 583 MiB | – |
