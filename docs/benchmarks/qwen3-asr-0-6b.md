# Qwen3-ASR 0.6B benchmarks

[All benchmarks](../benchmarks.md) · [How we measured](../benchmarks.md#how-we-measured) · [Run this model](../models/qwen3-asr.md)

![Results of Qwen3-ASR 0.6B on each device, for every engine](qwen3-asr-0-6b.png)

## All results

| Device | Setup | Engine | Time to finish | RTF | Peak memory | Real-time users |
|---|---|---|---|---|---|---|
| Ryzen 5 3600 CPU | 32-bit | Multimodal.cpp<br>audio.cpp<br>PyTorch | **6.59 s**<br>6.99 s<br>9.33 s | –<br>–<br>– | **3.36 GiB**<br>4.94 GiB<br>5.77 GiB | 1<br>1<br>0 |
| NVIDIA RTX 4090 | 32-bit | Multimodal.cpp<br>PyTorch | 260 ms<br>– | –<br>– | 4.11 GiB<br>4.08 GiB | 4<br>– |
| NVIDIA RTX 4090 | 16-bit | Multimodal.cpp<br>audio.cpp<br>PyTorch | **132 ms**<br>198 ms<br>197 ms | –<br>–<br>– | 3.25 GiB<br>3.25 GiB<br>**2.59 GiB** | **95**<br>17<br>54 |
| AMD Radeon RX 7900 XTX | 16-bit | Multimodal.cpp<br>audio.cpp<br>PyTorch | **212 ms**<br>392 ms<br>344 ms | –<br>–<br>– | **2.18 GiB**<br>2.89 GiB<br>2.36 GiB | **276**<br>29<br>161 |
| Galaxy S25 | 32-bit | Multimodal.cpp<br>audio.cpp | **4.50 s**<br>5.22 s | –<br>0.36 | **3.28 GiB**<br>5.19 GiB | 2<br>2 |
| Galaxy S25 Ultra | 32-bit | Multimodal.cpp<br>audio.cpp | **3.92 s**<br>4.58 s | 0.28<br>– | **3.28 GiB**<br>5.19 GiB | – |
| iPhone 17 Pro | 16-bit | Multimodal.cpp<br>audio.cpp | **1.20 s**<br>1.66 s | –<br>– | **1.93 GiB**<br>2.76 GiB | **6+**<br>5 |
| Apple M6 Mac CPU | 32-bit | Multimodal.cpp<br>audio.cpp<br>PyTorch | **1.92 s**<br>5.39 s<br>1.99 s | –<br>–<br>– | **3.31 GiB**<br>4.98 GiB<br>5.24 GiB | – |
| Apple M6 Mac GPU | 32-bit | Multimodal.cpp<br>audio.cpp<br>PyTorch | **1.20 s**<br>1.36 s<br>2.44 s | –<br>–<br>– | **3.10 GiB**<br>5.12 GiB<br>10.6 GiB | – |
