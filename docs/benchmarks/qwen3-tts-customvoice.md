# Qwen3-TTS CustomVoice benchmarks

[All benchmarks](../benchmarks.md) · [How we measured](../benchmarks.md#how-we-measured) · [Run this model](../models/qwen3-tts.md)

![Results of Qwen3-TTS CustomVoice on each device, for every engine](qwen3-tts-customvoice.png)

## All results

| Device | Setup | Engine | Time to finish | Peak memory | Real-time users |
|---|---|---|---|---|---|
| Ryzen 9 9950X CPU | 16-bit | Multimodal.cpp<br>audio.cpp<br>PyTorch | **3.63 s**<br>7.59 s<br>8.59 s | **2.43 GiB**<br>3.26 GiB<br>4.12 GiB | – |
| Ryzen 9 9950X CPU | 8-bit | Multimodal.cpp<br>audio.cpp | **2.87 s**<br>3.94 s | **1.79 GiB**<br>2.80 GiB | – |
| NVIDIA RTX 4090 | 16-bit | Multimodal.cpp<br>audio.cpp<br>PyTorch | 918 ms<br>**858 ms**<br>10.7 s | **2.46 GiB**<br>2.91 GiB<br>3.04 GiB | **6**<br>4<br>0 |
| AMD Radeon RX 7900 XTX | 32-bit | Multimodal.cpp<br>audio.cpp<br>PyTorch | **1.05 s**<br>1.43 s<br>4.89 s | **4.43 GiB**<br>4.74 GiB<br>6.46 GiB | **4**<br>2<br>1 |
| Apple M6 Mac CPU | 32-bit | Multimodal.cpp<br>audio.cpp<br>PyTorch | **2.27 s**<br>6.59 s<br>5.35 s | **4.65 GiB**<br>6.87 GiB<br>6.08 GiB | **1+**<br>0<br>0 |

## A paragraph

A paragraph gives 40 s of speech.

| Device | Setup | Engine | Time to finish | Peak memory |
|---|---|---|---|---|
| NVIDIA RTX 4090 | 16-bit, BF16 | Multimodal.cpp<br>PyTorch | **3.75 s**<br>64.4 s | **3.29 GiB**<br>3.45 GiB |
