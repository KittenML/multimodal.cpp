# KittenTTS Mini 0.8 benchmarks

[All benchmarks](../benchmarks.md) · [How we measured](../benchmarks.md#how-we-measured) · [Run this model](../models/kittentts.md)

![Results of KittenTTS Mini 0.8 on each device](kittentts-mini-0-8.png)

## All results

| Device | Setup | Engine | Time to finish | Peak memory | Real-time users |
|---|---|---|---|---|---|
| Ryzen 9 7950X3D CPU | 32-bit | Multimodal.cpp<br>audio.cpp<br>ONNX Runtime | **822 ms**<br>2.14 s<br>2.22 s | **415 MiB**<br>1.46 GiB<br>959 MiB | **5**<br>1<br>– |
| Ryzen 9 7950X3D CPU | 8-bit | Multimodal.cpp<br>audio.cpp<br>ONNX Runtime | **661 ms**<br>2.13 s<br>2.24 s | **387 MiB**<br>1.41 GiB<br>959 MiB | **7**<br>1<br>– |
| NVIDIA RTX 4090 | 32-bit | Multimodal.cpp<br>audio.cpp<br>ONNX Runtime | **137 ms**<br>217 ms<br>6.55 s | 1.17 GiB<br>2.09 GiB<br>**724 MiB** | **36**<br>15<br>0 |
| NVIDIA RTX 4090 | 8-bit | Multimodal.cpp<br>audio.cpp<br>ONNX Runtime | **191 ms**<br>222 ms<br>6.59 s | 1.29 GiB<br>2.11 GiB<br>**724 MiB** | **25**<br>15<br>0 |
| Galaxy S25 | 32-bit | Multimodal.cpp<br>audio.cpp | **2.21 s**<br>2.85 s | **361 MiB**<br>685 MiB | – |
