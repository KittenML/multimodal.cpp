# KittenTTS 2 Pico benchmarks

[All benchmarks](../benchmarks.md) · [How we measured](../benchmarks.md#how-we-measured) · [Run this model](../models/kittentts.md)

![Results of KittenTTS 2 Pico on each device](kittentts-2-pico.png)

## All results

| Device | Setup | Engine | Time to finish | RTF | Peak memory | Real-time users |
|---|---|---|---|---|---|---|
| Ryzen 9 7950X3D CPU | 32-bit | Multimodal.cpp<br>PyTorch | **109 ms**<br>374 ms | –<br>– | **201 MiB**<br>1.82 GiB | **43**<br>12 |
| Ryzen 9 7950X3D CPU | 8-bit | Multimodal.cpp<br>ONNX Runtime | **111 ms**<br>555 ms | –<br>0.045 | **205 MiB**<br>1.03 GiB | 44<br>– |
| Ryzen 9 7950X3D CPU | 4-bit | Multimodal.cpp<br>ONNX Runtime | **110 ms**<br>504 ms | 0.0072<br>0.041 | **210 MiB**<br>1.03 GiB | 44<br>– |
| NVIDIA RTX 4090 | 32-bit | Multimodal.cpp<br>PyTorch | **17.0 ms**<br>54.8 ms | –<br>– | **620 MiB**<br>658 MiB | **323**<br>57 |
| NVIDIA RTX 4090 | 8-bit | Multimodal.cpp | 16.8 ms | – | 630 MiB | 327 |
| NVIDIA RTX 4090 | 4-bit | Multimodal.cpp | 16.5 ms | 0.0014 | 620 MiB | 314 |
