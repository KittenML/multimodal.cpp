# Chatterbox Multilingual benchmarks

[All benchmarks](../benchmarks.md) · [How we measured](../benchmarks.md#how-we-measured) · [Run this model](../models/chatterbox.md)

![Results of Chatterbox Multilingual on each device](chatterbox-multilingual.png)

## All results

Mac CPU used six inference workers for both engines, with eight for audio.cpp at 8-bit.

| Device | Setup | Engine | Time to finish | Peak memory | Real-time users |
|---|---|---|---|---|---|
| NVIDIA RTX 4090 | 32-bit | Multimodal.cpp<br>audio.cpp<br>PyTorch | **762 ms**<br>1.13 s<br>3.74 s | 4.13 GiB<br>5.30 GiB<br>**3.93 GiB** | **4**<br>3<br>1 |
| NVIDIA RTX 4090 | 16-bit, FP16 | Multimodal.cpp<br>audio.cpp | **570 ms**<br>1.02 s | **2.36 GiB**<br>3.95 GiB | **5**<br>3 |
| NVIDIA RTX 4090 | 8-bit | Multimodal.cpp<br>audio.cpp | **525 ms**<br>957 ms | **1.72 GiB**<br>3.38 GiB | **6**<br>3 |
| AMD Radeon RX 7900 XTX | 32-bit | Multimodal.cpp<br>audio.cpp<br>PyTorch | **1.31 s**<br>2.59 s<br>4.76 s | **3.97 GiB**<br>5.14 GiB<br>5.65 GiB | **2**<br>1<br>1 |
| AMD Radeon RX 7900 XTX | 16-bit, FP16 | Multimodal.cpp<br>audio.cpp | **1.07 s**<br>2.20 s | **2.23 GiB**<br>3.73 GiB | **3**<br>2 |
| AMD Radeon RX 7900 XTX | 8-bit | Multimodal.cpp<br>audio.cpp | **988 ms**<br>2.16 s | **1.56 GiB**<br>3.25 GiB | **3**<br>1 |
| Apple M6 Mac CPU | 16-bit, FP16 | Multimodal.cpp<br>audio.cpp | **8.59 s**<br>11.6 s | – | – |
| Apple M6 Mac CPU | 8-bit | Multimodal.cpp<br>audio.cpp | **6.30 s**<br>9.08 s | – | – |
| Apple M6 Mac GPU | 16-bit, FP16 | Multimodal.cpp<br>audio.cpp | **2.08 s**<br>3.16 s | – | – |
| Apple M6 Mac GPU | 8-bit | Multimodal.cpp<br>audio.cpp | **1.64 s**<br>2.79 s | – | – |
