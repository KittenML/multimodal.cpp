# KittenTTS Micro 0.8 benchmarks

[All benchmarks](../benchmarks.md) · [How we measured](../benchmarks.md#how-we-measured) · [Run this model](../models/kittentts.md)

![Results of KittenTTS Micro 0.8 on each device](kittentts-micro-0-8.png)

## All results

| Device | Setup | Engine | Time to finish | Peak memory | Real-time users |
|---|---|---|---|---|---|
| Ryzen 9 9950X CPU | 32-bit | Multimodal.cpp | 296 ms | 254 MiB | 17 |
| Ryzen 9 9950X CPU | 8-bit | Multimodal.cpp<br>ONNX Runtime | **184 ms**<br>502 ms | **224 MiB**<br>777 MiB | **28**<br>10 |
| NVIDIA RTX 4090 | 32-bit | Multimodal.cpp | 131 ms | 1,000 MiB | 41 |
| NVIDIA RTX 4090 | 8-bit | Multimodal.cpp<br>ONNX Runtime | **165 ms**<br>429 ms | 920 MiB<br>**726 MiB** | **31**<br>11 |
| Apple M6 Mac CPU | 32-bit | Multimodal.cpp | 577 ms | 1.24 GiB | 7 |
| Apple M6 Mac CPU | 8-bit | Multimodal.cpp<br>ONNX Runtime | **330 ms**<br>531 ms | 790 MiB<br>**374 MiB** | **19**<br>7 |
