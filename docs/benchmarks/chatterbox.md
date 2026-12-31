# Chatterbox benchmarks

[All benchmarks](../benchmarks.md) · [How we measured](../benchmarks.md#how-we-measured) · [Run this model](../models/chatterbox.md)

![Results of Chatterbox on each device](chatterbox.png)

## All results

Mac CPU used six inference workers for both engines, with eight for audio.cpp at 8-bit.

| Device | Setup | Engine | Time to finish | Peak memory | Real-time users |
|---|---|---|---|---|---|
| NVIDIA RTX 4090 | 32-bit | Multimodal.cpp<br>audio.cpp<br>PyTorch | **771 ms**<br>1.13 s<br>3.68 s | 4.11 GiB<br>5.01 GiB<br>**3.93 GiB** | **3**<br>2<br>1 |
| NVIDIA RTX 4090 | 16-bit, FP16 | Multimodal.cpp<br>audio.cpp | **581 ms**<br>983 ms | **2.35 GiB**<br>3.76 GiB | **6**<br>3 |
| NVIDIA RTX 4090 | 8-bit | Multimodal.cpp<br>audio.cpp | **541 ms**<br>946 ms | **1.72 GiB**<br>3.02 GiB | **5**<br>3 |
| AMD Radeon RX 7900 XTX | 32-bit | Multimodal.cpp<br>audio.cpp<br>PyTorch | **1.30 s**<br>2.48 s<br>4.68 s | **3.97 GiB**<br>4.94 GiB<br>5.51 GiB | **2**<br>1<br>0 |
| AMD Radeon RX 7900 XTX | 16-bit, FP16 | Multimodal.cpp<br>audio.cpp | **1.06 s**<br>2.08 s | **2.21 GiB**<br>3.63 GiB | **3**<br>1 |
| AMD Radeon RX 7900 XTX | 8-bit | Multimodal.cpp<br>audio.cpp | **978 ms**<br>2.00 s | **1.55 GiB**<br>3.09 GiB | **3**<br>1 |
| Apple M6 Mac CPU | 16-bit, FP16 | Multimodal.cpp<br>audio.cpp | **8.62 s**<br>11.2 s | – | – |
| Apple M6 Mac CPU | 8-bit | Multimodal.cpp<br>audio.cpp | **6.36 s**<br>8.82 s | – | – |
| Apple M6 Mac GPU | 16-bit, FP16 | Multimodal.cpp<br>audio.cpp | **2.13 s**<br>2.95 s | – | – |
| Apple M6 Mac GPU | 8-bit | Multimodal.cpp<br>audio.cpp | **1.59 s**<br>2.61 s | – | – |
