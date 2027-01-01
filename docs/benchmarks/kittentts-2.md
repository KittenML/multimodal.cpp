# KittenTTS 2 benchmarks

[All benchmarks](../benchmarks.md) · [How we measured](../benchmarks.md#how-we-measured) · [Run this model](../models/kittentts.md)

![Results of KittenTTS 2 on each device](kittentts-2.png)

## All results

| Device | Setup | Engine | Time to finish | RTF | Peak memory | Real-time users |
|---|---|---|---|---|---|---|
| Ryzen 9 7950X3D CPU | mixed (ternary) | Multimodal.cpp<br>audio.cpp<br>PyTorch | **8.55 s**<br>20.3 s<br>48.8 s | –<br>–<br>– | **2.65 GiB**<br>7.09 GiB<br>7.82 GiB | 0<br>0<br>0 |
| Ryzen 9 7950X3D CPU | 8-bit | Multimodal.cpp<br>audio.cpp | **29.3 s**<br>30.4 s | –<br>– | **7.86 GiB**<br>8.13 GiB | 0<br>0 |
| NVIDIA RTX 4090 | mixed (ternary) | Multimodal.cpp<br>PyTorch | **610 ms**<br>4.24 s | 0.029<br>0.19 | 13.3 GiB<br>**6.44 GiB** | **8**<br>0 |
| NVIDIA RTX 4090 | 8-bit | Multimodal.cpp<br>audio.cpp | 2.52 s<br>2.51 s | –<br>0.12 | 6.86 GiB<br>6.81 GiB | 1<br>1 |
| AMD Radeon RX 7900 XTX | mixed (ternary) | Multimodal.cpp<br>PyTorch | **1.91 s**<br>12.3 s | –<br>– | 12.6 GiB<br>**6.67 GiB** | **2**<br>0 |
| AMD Radeon RX 7900 XTX | 8-bit | Multimodal.cpp<br>audio.cpp | 6.32 s<br>**6.01 s** | –<br>– | 6.78 GiB<br>6.69 GiB | 0<br>0 |
| Galaxy S25 | mixed (ternary) | Multimodal.cpp<br>audio.cpp | **4.82 s**<br>17.0 s | 1.1<br>3.9 | **2.19 GiB**<br>3.38 GiB | – |
| Galaxy S25 | 8-bit | Multimodal.cpp<br>audio.cpp | **12.6 s**<br>14.1 s | 2.4<br>2.7 | 4.41 GiB<br>4.43 GiB | 0<br>0 |
| Apple M6 Mac CPU | mixed (ternary) | Multimodal.cpp<br>audio.cpp<br>PyTorch | **6.49 s**<br>22.7 s<br>35.6 s | –<br>–<br>– | **1.93 GiB**<br>6.48 GiB<br>7.66 GiB | **2**<br>0<br>0 |
| Apple M6 Mac CPU | 8-bit | Multimodal.cpp<br>audio.cpp | 21.9 s<br>**21.3 s** | –<br>– | 7.58 GiB<br>**7.37 GiB** | 0<br>0 |
| Apple M6 Mac GPU | mixed (ternary) | Multimodal.cpp<br>PyTorch | **4.05 s**<br>16.4 s | –<br>– | **1.60 GiB**<br>6.89 GiB | **4**<br>1 |
| Apple M6 Mac GPU | 8-bit | Multimodal.cpp<br>audio.cpp | 11.5 s<br>11.4 s | –<br>– | **5.66 GiB**<br>6.10 GiB | 1<br>1 |
