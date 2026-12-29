# KittenTTS Nano 0.8 benchmarks

[All benchmarks](../benchmarks.md) · [How we measured](../benchmarks.md#how-we-measured) · [Run this model](../models/kittentts.md)

![Results of KittenTTS Nano 0.8 on each device](kittentts-nano-0-8.png)

## All results

| Device | Setup | Engine | Time to finish | Peak memory | Real-time users |
|---|---|---|---|---|---|
| Ryzen 9 7950X3D CPU | 32-bit | Multimodal.cpp<br>ONNX Runtime | **374 ms**<br>1.21 s | **167 MiB**<br>779 MiB | 13<br>– |
| Ryzen 9 7950X3D CPU | 8-bit | Multimodal.cpp<br>ONNX Runtime | **375 ms**<br>1.41 s | **204 MiB**<br>803 MiB | 14<br>– |
| NVIDIA RTX 4090 | 32-bit | Multimodal.cpp<br>ONNX Runtime | **139 ms**<br>489 ms | 898 MiB<br>**716 MiB** | **40**<br>10 |
| NVIDIA RTX 4090 | 8-bit | Multimodal.cpp<br>ONNX Runtime | **167 ms**<br>4.04 s | 1.09 GiB<br>**724 MiB** | **32**<br>0 |
