# KittenTTS 2 Nano benchmarks

[All benchmarks](../benchmarks.md) · [How we measured](../benchmarks.md#how-we-measured) · [Run this model](../models/kittentts.md)

![Results of KittenTTS 2 Nano on each device](kittentts-2-nano.png)

## All results

| Device | Setup | Engine | Time to finish | Peak memory | Real-time users |
|---|---|---|---|---|---|
| Ryzen 9 7950X3D CPU | 32-bit | Multimodal.cpp<br>PyTorch | **190 ms**<br>612 ms | **296 MiB**<br>2.19 GiB | **25**<br>8 |
| Ryzen 9 7950X3D CPU | 8-bit | Multimodal.cpp<br>ONNX Runtime | **190 ms**<br>900 ms | **305 MiB**<br>1.17 GiB | 25<br>– |
| Ryzen 9 7950X3D CPU | 4-bit | Multimodal.cpp<br>ONNX Runtime | **189 ms**<br>741 ms | **299 MiB**<br>1.11 GiB | 25<br>– |
| NVIDIA RTX 4090 | 32-bit | Multimodal.cpp<br>PyTorch | **20.7 ms**<br>63.4 ms | 924 MiB<br>**862 MiB** | **236**<br>45 |
| NVIDIA RTX 4090 | 8-bit | Multimodal.cpp | 21.0 ms | 924 MiB | 233 |
| NVIDIA RTX 4090 | 4-bit | Multimodal.cpp | 21.0 ms | 924 MiB | 235 |
