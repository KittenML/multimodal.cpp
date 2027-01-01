# Qwen3-TTS Base benchmarks

[All benchmarks](../benchmarks.md) · [How we measured](../benchmarks.md#how-we-measured) · [Run this model](../models/qwen3-tts.md)

![Results of Qwen3-TTS Base on each device, for every engine](qwen3-tts-base.png)

## All results

| Device | Setup | Engine | Time to finish | RTF | Peak memory | Real-time users |
|---|---|---|---|---|---|---|
| Ryzen 9 9950X CPU | 16-bit | Multimodal.cpp<br>audio.cpp<br>PyTorch | **5.62 s**<br>8.03 s<br>9.15 s | –<br>–<br>– | **2.65 GiB**<br>4.14 GiB<br>4.47 GiB | – |
| Ryzen 9 9950X CPU | 8-bit | Multimodal.cpp<br>audio.cpp | **2.82 s**<br>4.35 s | –<br>– | **1.85 GiB**<br>3.46 GiB | – |
| Ryzen 5 3600X CPU | 16-bit | Multimodal.cpp<br>audio.cpp | **11.8 s**<br>19.6 s | –<br>– | **2.63 GiB**<br>3.53 GiB | 0<br>0 |
| NVIDIA RTX 4090 | 32-bit | Multimodal.cpp<br>audio.cpp | – | –<br>– | 3.98 GiB<br>**3.60 GiB** | – |
| NVIDIA RTX 4090 | 16-bit | Multimodal.cpp<br>audio.cpp<br>PyTorch | 844 ms<br>**749 ms**<br>8.63 s | –<br>–<br>– | **2.48 GiB**<br>2.95 GiB<br>3.33 GiB | 3<br>**4**<br>0 |
| AMD Radeon RX 7900 XTX | 32-bit | Multimodal.cpp<br>audio.cpp<br>PyTorch | **744 ms**<br>981 ms<br>2.90 s | –<br>–<br>– | 4.08 GiB<br>4.13 GiB<br>5.84 GiB | **8**<br>2<br>0 |
| Galaxy S25 | 8-bit | Multimodal.cpp<br>audio.cpp | **3.47 s**<br>7.66 s | –<br>– | **1.42 GiB**<br>2.79 GiB | 0<br>0 |
| iPhone 17 Pro | 8-bit | Multimodal.cpp<br>audio.cpp | **1.53 s**<br>2.18 s | –<br>– | – | – |
| Apple M6 Mac CPU | 32-bit | Multimodal.cpp<br>audio.cpp<br>PyTorch | **6.11 s**<br>6.90 s<br>6.45 s | –<br>–<br>– | 8.54 GiB<br>8.50 GiB<br>**8.17 GiB** | **1**<br>0<br>0 |
| Apple M6 Mac GPU | 16-bit | Multimodal.cpp<br>audio.cpp<br>PyTorch | **1.98 s**<br>2.86 s<br>2.82 s | 0.40<br>0.59<br>0.62 | **2.03 GiB**<br>3.92 GiB<br>4.61 GiB | – |

## A paragraph, and a voice without its transcript

A paragraph gives 30 s of speech, a sentence 4 s.

| Device | Setup | Engine | Time to finish | Peak memory |
|---|---|---|---|---|
| NVIDIA RTX 4090 | 16-bit, BF16, paragraph | Multimodal.cpp<br>PyTorch | **3.01 s**<br>54.5 s | **2.55 GiB**<br>3.67 GiB |
| NVIDIA RTX 4090 | 16-bit, BF16, sentence, no reference transcript | Multimodal.cpp<br>PyTorch | **561 ms**<br>9.48 s | **2.44 GiB**<br>3.07 GiB |
