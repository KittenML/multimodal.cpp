# Qwen3-TTS 1.7B VoiceDesign benchmarks

[All benchmarks](../benchmarks.md) · [How we measured](../benchmarks.md#how-we-measured) · [Run this model](../models/qwen3-tts.md#17b-voicedesign)

![Results of Qwen3-TTS 1.7B VoiceDesign on each device, for every engine](qwen3-tts-1-7b-voicedesign.png)

## All results

| Device | Setup | Engine | Time to finish | RTF | Peak memory | Real-time users |
|---|---|---|---|---|---|---|
| Ryzen 9 7900X CPU | 32-bit | Multimodal.cpp<br>audio.cpp<br>PyTorch | 19.2 s<br>**18.0 s**<br>50.2 s | 2.2<br>2.5<br>5.6 | 7.98 GiB<br>7.87 GiB<br>11.3 GiB | – |
| Ryzen 9 7900X CPU | 16-bit | Multimodal.cpp<br>audio.cpp<br>PyTorch | 9.72 s<br>9.89 s<br>16.0 s | 1.1<br>1.4<br>1.9 | **4.45 GiB**<br>4.95 GiB<br>6.06 GiB | 0<br>0<br>0 |
| Ryzen 9 7900X CPU | 8-bit | Multimodal.cpp<br>audio.cpp | **4.50 s**<br>6.39 s | 0.65<br>0.90 | **2.68 GiB**<br>3.56 GiB | 1<br>1 |
| NVIDIA RTX 4090 | 32-bit | Multimodal.cpp<br>audio.cpp<br>PyTorch | 1.53 s<br>**1.48 s**<br>5.20 s | 0.19<br>0.19<br>0.67 | 7.25 GiB<br>7.17 GiB<br>8.90 GiB | 2<br>2<br>1 |
| NVIDIA RTX 4090 | 16-bit | Multimodal.cpp<br>audio.cpp<br>PyTorch | 905 ms<br>915 ms<br>6.63 s | 0.12<br>0.12<br>0.80 | 4.22 GiB<br>4.22 GiB<br>4.70 GiB | 4<br>4<br>1 |
| NVIDIA RTX 4090 | 8-bit | Multimodal.cpp<br>audio.cpp | 732 ms<br>733 ms | 0.090<br>0.090 | 2.85 GiB<br>2.86 GiB | 4<br>**5** |
| AMD Radeon RX 7900 XTX | 32-bit | Multimodal.cpp<br>audio.cpp<br>PyTorch | **1.90 s**<br>2.51 s<br>8.77 s | 0.25<br>0.33<br>1.1 | 7.23 GiB<br>7.34 GiB<br>9.36 GiB | **10**<br>1<br>0 |
| AMD Radeon RX 7900 XTX | 16-bit | Multimodal.cpp<br>audio.cpp<br>PyTorch | **1.46 s**<br>2.07 s<br>6.73 s | 0.19<br>0.27<br>0.88 | **4.15 GiB**<br>4.44 GiB<br>5.06 GiB | **10**<br>2<br>1 |
| AMD Radeon RX 7900 XTX | 8-bit | Multimodal.cpp<br>audio.cpp | **1.11 s**<br>1.91 s | 0.15<br>0.24 | **2.87 GiB**<br>3.29 GiB | **16+**<br>2 |
| Galaxy S25 | 8-bit | Multimodal.cpp<br>audio.cpp | **9.40 s**<br>16.5 s | 1.2<br>2.0 | **2.38 GiB**<br>3.76 GiB | 0<br>0 |
| iPhone 17 Pro | 8-bit | Multimodal.cpp<br>audio.cpp | 6.40 s<br>– | –<br>– | – | – |
| Apple M6 Mac CPU | 32-bit | Multimodal.cpp<br>audio.cpp<br>PyTorch | **9.70 s**<br>12.2 s<br>13.7 s | 1.2<br>1.7<br>1.5 | **10.3 GiB**<br>11.7 GiB<br>12.2 GiB | 0<br>0<br>0 |
| Apple M6 Mac CPU | 16-bit | Multimodal.cpp<br>audio.cpp<br>PyTorch | **6.22 s**<br>36.3 s<br>– | 0.74<br>4.7<br>– | 8.53 GiB<br>**8.21 GiB**<br>– | **1**<br>0<br>– |
| Apple M6 Mac CPU | 8-bit | Multimodal.cpp<br>audio.cpp | **3.44 s**<br>5.87 s | 0.47<br>0.78 | **5.33 GiB**<br>7.10 GiB | 1<br>1 |
| Apple M6 Mac GPU | 16-bit | Multimodal.cpp<br>audio.cpp<br>PyTorch | **4.17 s**<br>5.01 s<br>– | 0.56<br>0.62<br>– | **7.06 GiB**<br>8.78 GiB<br>– | 1<br>1<br>– |
| Apple M6 Mac GPU | 8-bit | Multimodal.cpp<br>audio.cpp | **2.51 s**<br>3.15 s | 0.34<br>0.41 | **4.73 GiB**<br>5.92 GiB | 1<br>1 |

## A paragraph

A paragraph gives about 20 s of speech, a sentence 5 s.

| Device | Setup | Engine | Time to finish | RTF | Peak memory |
|---|---|---|---|---|---|
| NVIDIA RTX 4090 | 16-bit, BF16, paragraph | Multimodal.cpp<br>audio.cpp<br>PyTorch | **4.30 s**<br>4.72 s<br>32.9 s | 0.12<br>0.12<br>0.80 | **5.01 GiB**<br>5.42 GiB<br>5.38 GiB |
| NVIDIA RTX 4090 | 8-bit, paragraph | Multimodal.cpp<br>audio.cpp | 3.24 s<br>**3.05 s** | 0.092<br>0.090 | **3.61 GiB**<br>4.00 GiB |
| AMD Radeon RX 7900 XTX | 16-bit, BF16, paragraph | Multimodal.cpp<br>audio.cpp<br>PyTorch | **7.13 s**<br>10.5 s<br>30.8 s | 0.19<br>0.28<br>0.84 | **4.98 GiB**<br>5.41 GiB<br>5.35 GiB |
| AMD Radeon RX 7900 XTX | 8-bit, paragraph | Multimodal.cpp<br>audio.cpp | **5.67 s**<br>10.0 s | 0.15<br>0.25 | **3.54 GiB**<br>4.43 GiB |
