# Qwen3-ASR 0.6B benchmarks

[All benchmarks](../benchmarks.md) · [How we measured](../benchmarks.md#how-we-measured) · [Run this model](../models/qwen3-asr.md)

![Results of Qwen3-ASR 0.6B on each device, for every engine](qwen3-asr-0-6b.png)

## All results

| Device | Setup | Engine | Time to finish | Peak memory | Real-time users |
|---|---|---|---|---|---|
| Ryzen 5 3600 CPU | 32-bit | Multimodal.cpp<br>audio.cpp<br>PyTorch | **6.59 s**<br>6.99 s<br>9.33 s | **3.36 GiB**<br>4.94 GiB<br>5.77 GiB | 1<br>1<br>0 |
| NVIDIA RTX 4090 | 32-bit | Multimodal.cpp<br>PyTorch | 260 ms<br>– | 4.11 GiB<br>4.08 GiB | 4<br>– |
| NVIDIA RTX 4090 | 16-bit | Multimodal.cpp<br>audio.cpp<br>PyTorch | **130 ms**<br>221 ms<br>301 ms | 3.10 GiB<br>3.13 GiB<br>**2.72 GiB** | 32<br>15<br>**63** |
| AMD Radeon RX 7900 XTX | 16-bit | Multimodal.cpp<br>audio.cpp<br>PyTorch | **263 ms**<br>418 ms<br>762 ms | 2.79 GiB<br>2.86 GiB<br>**2.23 GiB** | 54<br>28<br>**144** |
| Galaxy S25 | 32-bit | Multimodal.cpp<br>audio.cpp | 6.07 s<br>**5.32 s** | **3.27 GiB**<br>5.19 GiB | 1<br>**2** |
| Galaxy S25 Ultra | 32-bit | Multimodal.cpp<br>audio.cpp | 6.25 s<br>**4.58 s** | **3.28 GiB**<br>5.19 GiB | – |
| iPhone 17 Pro | 16-bit | Multimodal.cpp<br>audio.cpp | **1.20 s**<br>1.66 s | **1.93 GiB**<br>2.76 GiB | **6+**<br>5 |
| Apple M6 Mac CPU | 32-bit | Multimodal.cpp<br>audio.cpp<br>PyTorch | 3.91 s<br>4.23 s<br>**2.28 s** | **3.37 GiB**<br>6.07 GiB<br>5.00 GiB | – |
| Apple M6 Mac GPU | 32-bit | Multimodal.cpp<br>audio.cpp<br>PyTorch | **1.20 s**<br>1.36 s<br>2.44 s | **3.10 GiB**<br>5.12 GiB<br>10.6 GiB | – |
