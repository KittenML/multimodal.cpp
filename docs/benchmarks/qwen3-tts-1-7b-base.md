# Qwen3-TTS 1.7B Base benchmarks

[All benchmarks](../benchmarks.md) · [How we measured](../benchmarks.md#how-we-measured) · [Run this model](../models/qwen3-tts.md#17b-base)

![Results of Qwen3-TTS 1.7B Base on each device, for every engine](qwen3-tts-1-7b-base.png)

## All results

| Device | Setup | Engine | Time to finish | RTF | Peak memory | Real-time users |
|---|---|---|---|---|---|---|
| Ryzen 9 7900X CPU | 32-bit | Multimodal.cpp<br>audio.cpp<br>PyTorch | **18.3 s**<br>20.4 s<br>42.7 s | 2.3<br>2.9<br>5.9 | **8.14 GiB**<br>8.89 GiB<br>11.4 GiB | – |
| Ryzen 9 7900X CPU | 16-bit | Multimodal.cpp<br>audio.cpp<br>PyTorch | **8.83 s**<br>12.6 s<br>14.4 s | 1.2<br>1.8<br>2.1 | **4.57 GiB**<br>5.96 GiB<br>6.54 GiB | 0<br>0<br>0 |
| Ryzen 9 7900X CPU | 8-bit | Multimodal.cpp<br>audio.cpp | **5.29 s**<br>9.28 s | 0.72<br>1.3 | **2.88 GiB**<br>4.62 GiB | **1**<br>0 |
| NVIDIA RTX 4090 | 32-bit | Multimodal.cpp<br>audio.cpp<br>PyTorch | **1.43 s**<br>1.47 s<br>5.08 s | 0.19<br>0.19<br>0.67 | 7.37 GiB<br>7.51 GiB<br>9.91 GiB | 2<br>2<br>1 |
| NVIDIA RTX 4090 | 16-bit | Multimodal.cpp<br>audio.cpp<br>PyTorch | 896 ms<br>902 ms<br>6.11 s | 0.12<br>0.12<br>0.80 | **4.38 GiB**<br>4.62 GiB<br>5.48 GiB | 4<br>4<br>1 |
| NVIDIA RTX 4090 | 8-bit | Multimodal.cpp<br>audio.cpp | 728 ms<br>**682 ms** | 0.094<br>0.094 | **2.97 GiB**<br>3.27 GiB | 4<br>4 |
| AMD Radeon RX 7900 XTX | 32-bit | Multimodal.cpp<br>audio.cpp<br>PyTorch | **1.97 s**<br>2.72 s<br>8.52 s | 0.26<br>0.37<br>1.2 | **7.23 GiB**<br>7.93 GiB<br>9.84 GiB | **10**<br>1<br>0 |
| AMD Radeon RX 7900 XTX | 16-bit | Multimodal.cpp<br>audio.cpp<br>PyTorch | **1.54 s**<br>2.22 s<br>7.06 s | 0.20<br>0.30<br>0.92 | **4.31 GiB**<br>5.07 GiB<br>5.73 GiB | **9**<br>1<br>1 |
| AMD Radeon RX 7900 XTX | 8-bit | Multimodal.cpp<br>audio.cpp | **1.09 s**<br>1.96 s | 0.16<br>0.27 | **2.82 GiB**<br>3.66 GiB | **12**<br>2 |
| Galaxy S25 | 8-bit | Multimodal.cpp<br>audio.cpp | **8.83 s**<br>17.4 s | –<br>– | **2.55 GiB**<br>4.49 GiB | 0<br>0 |
| iPhone 17 Pro | 8-bit | Multimodal.cpp<br>audio.cpp | 5.69 s<br>– | –<br>– | – | – |
| Apple M6 Mac CPU | 32-bit | Multimodal.cpp<br>audio.cpp<br>PyTorch | **10.7 s**<br>16.5 s<br>12.0 s | 1.3<br>2.5<br>1.7 | **10.5 GiB**<br>11.4 GiB<br>12.7 GiB | 0<br>0<br>0 |
| Apple M6 Mac CPU | 16-bit | Multimodal.cpp<br>audio.cpp<br>PyTorch | **6.97 s**<br>39.8 s<br>218 s | 0.91<br>6.2<br>– | 8.91 GiB<br>10.2 GiB<br>**5.60 GiB** | 0<br>0<br>0 |
| Apple M6 Mac CPU | 8-bit | Multimodal.cpp<br>audio.cpp | **4.03 s**<br>8.38 s | 0.55<br>1.3 | **5.56 GiB**<br>8.53 GiB | **1**<br>0 |
| Apple M6 Mac GPU | 16-bit | Multimodal.cpp<br>audio.cpp<br>PyTorch | **4.22 s**<br>4.94 s<br>– | 0.57<br>0.67<br>– | **8.11 GiB**<br>9.34 GiB<br>– | 1<br>1<br>– |
| Apple M6 Mac GPU | 8-bit | Multimodal.cpp<br>audio.cpp | **2.70 s**<br>3.21 s | 0.36<br>0.46 | **5.03 GiB**<br>6.46 GiB | 1<br>1 |

## A paragraph

A paragraph gives about 20 s of speech, a sentence 5 s.

| Device | Setup | Engine | Time to finish | RTF | Peak memory |
|---|---|---|---|---|---|
| NVIDIA RTX 4090 | 16-bit, BF16, paragraph | Multimodal.cpp<br>audio.cpp<br>PyTorch | 3.95 s<br>**3.87 s**<br>26.7 s | 0.12<br>0.12<br>0.80 | **4.44 GiB**<br>5.35 GiB<br>5.54 GiB |
| NVIDIA RTX 4090 | 8-bit, paragraph | Multimodal.cpp<br>audio.cpp | 2.85 s<br>2.87 s | 0.091<br>0.090 | **3.04 GiB**<br>3.94 GiB |
| AMD Radeon RX 7900 XTX | 16-bit, BF16, paragraph | Multimodal.cpp<br>audio.cpp<br>PyTorch | **6.03 s**<br>9.09 s<br>27.8 s | 0.19<br>0.29<br>0.85 | **4.34 GiB**<br>5.41 GiB<br>5.95 GiB |
| AMD Radeon RX 7900 XTX | 8-bit, paragraph | Multimodal.cpp<br>audio.cpp | **4.79 s**<br>7.69 s | 0.15<br>0.26 | **2.85 GiB**<br>3.87 GiB |
