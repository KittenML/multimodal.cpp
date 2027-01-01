# BreezeTTS 2 benchmarks

[All benchmarks](../benchmarks.md) · [How we measured](../benchmarks.md#how-we-measured) · [Run this model](../models/breeze.md)

![Results of BreezeTTS 2 on each device, for every engine](breezetts-2.png)

## All results

| Device | Setup | Engine | Time to finish | RTF | Peak memory | Real-time users |
|---|---|---|---|---|---|---|
| EPYC 7713 CPU | 32-bit | Multimodal.cpp<br>Breeze.cpp<br>PyTorch | 29.3 s<br>28.9 s<br>48.3 s | –<br>–<br>– | **10.9 GiB**<br>12.4 GiB<br>19.9 GiB | 0<br>0<br>0 |
| NVIDIA RTX 4090 | 16-bit, F16 cache | Multimodal.cpp<br>audio.cpp | 2.82 s<br>**2.51 s** | –<br>– | 6.41 GiB<br>6.40 GiB | 2<br>2 |
| NVIDIA RTX 4090 | 16-bit, BF16 cache | Multimodal.cpp<br>PyTorch | 1.37 s<br>**1.20 s** | –<br>– | 16.3 GiB<br>16.6 GiB | 2<br>2 |
| AMD Radeon RX 7900 XTX | 32-bit | Multimodal.cpp<br>PyTorch | **5.33 s**<br>26.0 s | –<br>– | **15.3 GiB**<br>21.2 GiB | **1+**<br>0 |
| AMD Radeon RX 7900 XTX | 16-bit | Multimodal.cpp<br>audio.cpp | 5.70 s<br>5.79 s | –<br>– | 6.72 GiB<br>6.63 GiB | 0<br>0 |
| Galaxy S25 | 8-bit | Multimodal.cpp<br>audio.cpp | 19.7 s<br>20.3 s | –<br>– | 4.80 GiB<br>4.87 GiB | 0<br>0 |
| iPhone 17 Pro | 8-bit | Multimodal.cpp<br>audio.cpp | 11.1 s<br>– | –<br>– | 2.24 GiB<br>– | – |
| Apple M6 Mac CPU | 16-bit | Multimodal.cpp<br>audio.cpp<br>PyTorch | **7.98 s**<br>30.5 s<br>10.1 s | 1.7<br>6.7<br>2.4 | 8.98 GiB<br>8.95 GiB<br>**6.78 GiB** | 0<br>0<br>0 |
| Apple M4 Mac GPU | 8-bit | Multimodal.cpp<br>audio.cpp | 2.84 s<br>2.84 s | –<br>– | – | 0<br>0 |
| Apple M6 Mac GPU | 16-bit | Multimodal.cpp<br>audio.cpp<br>PyTorch | 6.11 s<br>**5.95 s**<br>13.7 s | 1.3<br>1.3<br>3.2 | 10.0 GiB<br>**9.79 GiB**<br>10.3 GiB | 0<br>0<br>0 |
