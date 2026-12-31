# KittenTTS Mini 0.8 benchmarks

[All benchmarks](../benchmarks.md) · [How we measured](../benchmarks.md#how-we-measured) · [Run this model](../models/kittentts.md)

![Results of KittenTTS Mini 0.8 on each device](kittentts-mini-0-8.png)

## All results

| Device | Setup | Engine | Time to finish | Peak memory | Real-time users |
|---|---|---|---|---|---|
| Ryzen 9 9950X CPU | 32-bit | Multimodal.cpp<br>audio.cpp | **543 ms**<br>2.13 s | **419 MiB**<br>1.46 GiB | **8**<br>2 |
| Ryzen 9 9950X CPU | 8-bit | Multimodal.cpp<br>audio.cpp<br>ONNX Runtime | **315 ms**<br>2.04 s<br>911 ms | **357 MiB**<br>1.42 GiB<br>954 MiB | **17**<br>2<br>5 |
| NVIDIA RTX 4090 | 32-bit | Multimodal.cpp<br>audio.cpp | **133 ms**<br>215 ms | **1.17 GiB**<br>1.98 GiB | **38**<br>15 |
| NVIDIA RTX 4090 | 8-bit | Multimodal.cpp<br>audio.cpp<br>ONNX Runtime | **192 ms**<br>220 ms<br>798 ms | 1.29 GiB<br>1.99 GiB<br>**726 MiB** | **25**<br>15<br>6 |
| Galaxy S25 | 32-bit | Multimodal.cpp<br>audio.cpp | **2.21 s**<br>2.85 s | **361 MiB**<br>685 MiB | – |
| Apple M6 Mac CPU | 32-bit | Multimodal.cpp | 1.07 s | 2.64 GiB | 4 |
| Apple M6 Mac CPU | 8-bit | Multimodal.cpp<br>ONNX Runtime | **556 ms**<br>1.02 s | 1.48 GiB<br>**443 MiB** | **7**<br>4 |
