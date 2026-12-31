# KittenTTS Micro 0.8 benchmarks

[All benchmarks](../benchmarks.md) · [How we measured](../benchmarks.md#how-we-measured) · [Run this model](../models/kittentts.md)

![Results of KittenTTS Micro 0.8 on each device](kittentts-micro-0-8.png)

## All results

| Device | Setup | Engine | Time to finish | Peak memory | Real-time users |
|---|---|---|---|---|---|
| Ryzen 9 7950X3D CPU | 32-bit | Multimodal.cpp<br>ONNX Runtime | **407 ms**<br>1.34 s | **251 MiB**<br>783 MiB | 12<br>– |
| Ryzen 9 7950X3D CPU | 8-bit | Multimodal.cpp<br>ONNX Runtime | **391 ms**<br>1.38 s | **253 MiB**<br>783 MiB | 13<br>– |
| NVIDIA RTX 4090 | 32-bit | Multimodal.cpp<br>ONNX Runtime | **135 ms**<br>4.00 s | 990 MiB<br>**724 MiB** | **39**<br>0 |
| NVIDIA RTX 4090 | 8-bit | Multimodal.cpp<br>ONNX Runtime | **169 ms**<br>4.04 s | 914 MiB<br>**726 MiB** | **30**<br>0 |
