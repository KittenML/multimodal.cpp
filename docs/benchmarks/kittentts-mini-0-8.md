# KittenTTS Mini 0.8 benchmarks

[All benchmarks](../benchmarks.md) · [How we measured](../benchmarks.md#how-we-measured) · [Run this model](../models/kittentts.md)

![Results of KittenTTS Mini 0.8 on each device](kittentts-mini-0-8.png)

## All results

| Device | Setup | Engine | Time to finish | Peak memory | Real-time users |
|---|---|---|---|---|---|
| Ryzen 9 9950X3D CPU | 32-bit | Multimodal.cpp<br>audio.cpp<br>ONNX Runtime | **560 ms**<br>2.15 s<br>917 ms | **417 MiB**<br>1.47 GiB<br>954 MiB | **8**<br>2<br>5 |
| Ryzen 9 9950X3D CPU | 8-bit | Multimodal.cpp<br>audio.cpp<br>ONNX Runtime | **308 ms**<br>2.05 s<br>932 ms | **357 MiB**<br>1.42 GiB<br>954 MiB | **17**<br>2<br>5 |
| NVIDIA RTX 4090 | 32-bit | Multimodal.cpp<br>audio.cpp<br>ONNX Runtime | **133 ms**<br>215 ms<br>798 ms | 1.17 GiB<br>1.98 GiB<br>**726 MiB** | **38**<br>15<br>6 |
| NVIDIA RTX 4090 | 8-bit | Multimodal.cpp<br>audio.cpp<br>ONNX Runtime | **192 ms**<br>220 ms<br>840 ms | 1.29 GiB<br>1.99 GiB<br>**726 MiB** | **25**<br>15<br>5 |
| Galaxy S25 | 32-bit | Multimodal.cpp<br>audio.cpp | **2.21 s**<br>2.85 s | **361 MiB**<br>685 MiB | – |
| Apple M6 Mac CPU | 32-bit | Multimodal.cpp<br>ONNX Runtime | 1.07 s<br>**1.02 s** | 2.64 GiB<br>**443 MiB** | 4<br>4 |
| Apple M6 Mac CPU | 8-bit | Multimodal.cpp<br>ONNX Runtime | **556 ms**<br>1.02 s | 1.48 GiB<br>**443 MiB** | **7**<br>4 |
