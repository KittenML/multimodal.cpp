# Qwen3-TTS CustomVoice benchmarks

[All benchmarks](../benchmarks.md) · [How we measured](../benchmarks.md#how-we-measured) · [Run this model](../models/qwen3-tts.md)

![Results of Qwen3-TTS CustomVoice on each device, for every engine](qwen3-tts-customvoice.png)

## All results

| Device | Setup | Engine | Time to finish | RTF | Peak memory | Real-time users |
|---|---|---|---|---|---|---|
| Ryzen 9 9950X CPU | 16-bit | Multimodal.cpp<br>audio.cpp<br>PyTorch | **3.63 s**<br>7.59 s<br>8.59 s | –<br>–<br>– | **2.43 GiB**<br>3.26 GiB<br>4.12 GiB | – |
| Ryzen 9 9950X CPU | 8-bit | Multimodal.cpp<br>audio.cpp | **2.87 s**<br>3.94 s | –<br>– | **1.79 GiB**<br>2.80 GiB | – |
| NVIDIA RTX 4090 | 16-bit | Multimodal.cpp<br>audio.cpp<br>PyTorch | 918 ms<br>**858 ms**<br>10.7 s | –<br>–<br>– | **2.46 GiB**<br>2.91 GiB<br>3.04 GiB | **6**<br>4<br>0 |
| AMD Radeon RX 7900 XTX | 32-bit | Multimodal.cpp<br>audio.cpp<br>PyTorch | **1.05 s**<br>1.43 s<br>4.89 s | –<br>–<br>– | **4.43 GiB**<br>4.74 GiB<br>6.46 GiB | **4**<br>2<br>1 |
| Galaxy S25 | 8-bit | Multimodal.cpp<br>audio.cpp | **9.84 s**<br>17.6 s | –<br>– | **1.55 GiB**<br>2.65 GiB | 0<br>0 |
| iPhone 17 Pro | 8-bit | Multimodal.cpp<br>audio.cpp | 4.27 s<br>4.31 s | –<br>0.57 | **958 MiB**<br>1.79 GiB | – |
| Apple M6 Mac CPU | 32-bit | Multimodal.cpp<br>audio.cpp<br>PyTorch | **5.34 s**<br>6.39 s<br>6.43 s | –<br>–<br>– | 8.24 GiB<br>7.27 GiB<br>**6.89 GiB** | 1<br>1<br>1 |
| Apple M6 Mac GPU | 16-bit | Multimodal.cpp<br>audio.cpp<br>PyTorch | 2.47 s<br>**2.40 s**<br>3.09 s | 0.38<br>0.45<br>0.52 | **1.75 GiB**<br>2.98 GiB<br>3.10 GiB | – |

## A paragraph

A paragraph gives 40 s of speech.

| Device | Setup | Engine | Time to finish | Peak memory |
|---|---|---|---|---|
| NVIDIA RTX 4090 | 16-bit, BF16 | Multimodal.cpp<br>PyTorch | **3.93 s**<br>66.9 s | **3.29 GiB**<br>3.45 GiB |
