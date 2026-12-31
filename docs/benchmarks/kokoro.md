# Kokoro benchmarks

[All benchmarks](../benchmarks.md) · [How we measured](../benchmarks.md#how-we-measured) · [Run this model](../models/kokoro.md)

![Results of Kokoro on each device](kokoro.png)

## All results

| Device | Setup | Engine | Time to finish | Peak memory | Real-time users |
|---|---|---|---|---|---|
| Ryzen 5 3600 CPU | 32-bit | Multimodal.cpp<br>audio.cpp<br>PyTorch | **2.42 s**<br>6.58 s<br>5.52 s | **1.46 GiB**<br>2.00 GiB<br>3.75 GiB | **2+**<br>0<br>0 |
| NVIDIA RTX 4090 | 32-bit | Multimodal.cpp<br>audio.cpp<br>PyTorch | **58.3 ms**<br>313 ms<br>94.1 ms | 1.73 GiB<br>2.42 GiB<br>**1.67 GiB** | **64+**<br>4<br>16 |
| AMD Radeon RX 7900 XTX | 32-bit | Multimodal.cpp<br>audio.cpp<br>PyTorch | **113 ms**<br>631 ms<br>367 ms | **1.40 GiB**<br>2.16 GiB<br>1.95 GiB | **65**<br>7<br>11 |
| Galaxy S25 | 32-bit | Multimodal.cpp<br>Original ONNX app | **717 ms**<br>820 ms | **527 MiB**<br>558 MiB | – |
| Galaxy S25 | 5 s of speech, 32-bit | Multimodal.cpp<br>audio.cpp | **1.28 s**<br>3.36 s | **445 MiB**<br>932 MiB | **2**<br>1 |
| iPhone 17 Pro | 32-bit | Multimodal.cpp<br>audio.cpp | **1.03 s**<br>1.12 s | **536 MiB**<br>615 MiB | – |
| Apple M6 Mac CPU | 32-bit | Multimodal.cpp<br>audio.cpp<br>PyTorch | **651 ms**<br>1.20 s<br>904 ms | **1,006 MiB**<br>2.33 GiB<br>3.38 GiB | **5**<br>3<br>4 |
| Apple M6 Mac GPU | 32-bit | Multimodal.cpp<br>audio.cpp<br>PyTorch | **420 ms**<br>666 ms<br>500 ms | **892 MiB**<br>1.01 GiB<br>5.03 GiB | – |

## Streaming

Paragraphs of text with `stream` on: the time until the first audio arrives, and until the last.

| Device | Setup | Engine | First audio | Time to finish | Peak memory |
|---|---|---|---|---|---|
| NVIDIA RTX 4090 | 30 s of speech, 32-bit | Multimodal.cpp<br>PyTorch | **80 ms**<br>181 ms | **86 ms**<br>237 ms | 2.58 GiB<br>**2.07 GiB** |
| NVIDIA RTX 4090 | 3 minutes of speech, 32-bit | Multimodal.cpp<br>PyTorch | **112 ms**<br>196 ms | **418 ms**<br>1.15 s | 2.73 GiB<br>**2.07 GiB** |
