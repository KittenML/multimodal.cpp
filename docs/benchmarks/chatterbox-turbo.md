# Chatterbox Turbo benchmarks

[All benchmarks](../benchmarks.md) · [How we measured](../benchmarks.md#how-we-measured) · [Run this model](../models/chatterbox-turbo.md)

![Results of Chatterbox Turbo on each device](chatterbox-turbo.png)

## All results

| Device | Setup | Engine | Time to finish | RTF | Peak memory | Real-time users |
|---|---|---|---|---|---|---|
| Ryzen 5 3600 CPU | 32-bit | Multimodal.cpp<br>audio.cpp<br>PyTorch | **4.26 s**<br>8.24 s<br>8.16 s | –<br>–<br>– | **1.98 GiB**<br>6.06 GiB<br>6.04 GiB | 0<br>0<br>0 |
| NVIDIA RTX 4090 | 32-bit | Multimodal.cpp<br>PyTorch | **164 ms**<br>565 ms | –<br>– | **3.08 GiB**<br>3.29 GiB | – |
| NVIDIA Tesla T4 | 32-bit | Multimodal.cpp<br>audio.cpp | **606 ms**<br>1.68 s | –<br>– | **2.90 GiB**<br>3.39 GiB | – |
| AMD Radeon RX 7900 XTX | 32-bit | Multimodal.cpp<br>audio.cpp<br>PyTorch | **344 ms**<br>1.56 s<br>1.36 s | –<br>–<br>– | **3.72 GiB**<br>4.85 GiB<br>4.16 GiB | 2+<br>1+<br>1 |
| Galaxy S25 | 32-bit | Multimodal.cpp<br>Original ONNX app | **3.05 s**<br>7.61 s | –<br>– | **1.87 GiB**<br>2.52 GiB | 0<br>0 |
| Galaxy S25 | 4 s of speech, 8-bit | Multimodal.cpp<br>audio.cpp | **12.4 s**<br>13.5 s | 2.7<br>2.7 | **2.24 GiB**<br>3.80 GiB | 0<br>0 |
| iPhone 17 Pro | 8-bit | Multimodal.cpp<br>audio.cpp | **973 ms**<br>1.71 s | –<br>– | **1.05 GiB**<br>3.11 GiB | – |
| Apple M6 Mac CPU | 8-bit | Multimodal.cpp<br>audio.cpp | **1.01 s**<br>2.44 s | –<br>– | **2.20 GiB**<br>4.46 GiB | – |
| Apple M6 Mac CPU | 32-bit | Multimodal.cpp<br>PyTorch | 2.73 s<br>**2.16 s** | 0.78<br>0.61 | 3.84 GiB<br>3.91 GiB | 1<br>1 |
| Apple M6 Mac GPU | 8-bit | Multimodal.cpp<br>audio.cpp | **568 ms**<br>981 ms | –<br>– | **1.54 GiB**<br>3.21 GiB | – |
| Apple M6 Mac GPU | 32-bit | Multimodal.cpp<br>PyTorch | **1.16 s**<br>3.06 s | 0.34<br>0.87 | **2.92 GiB**<br>6.20 GiB | **2**<br>1 |
