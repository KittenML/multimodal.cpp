# KittenTTS Micro 0.8 benchmarks

[All benchmarks](../benchmarks.md) · [How we measured](../benchmarks.md#how-we-measured) · [Run this model](../models/kittentts.md)

![Results of KittenTTS Micro 0.8 on each device](kittentts-micro-0-8.png)

## All results

| Device | Setup | Engine | Time to finish | Peak memory | Real-time users |
|---|---|---|---|---|---|
| Ryzen 9 9950X3D CPU | 32-bit | Multimodal.cpp<br>ONNX Runtime | **306 ms**<br>494 ms | **254 MiB**<br>777 MiB | **17**<br>10 |
| Ryzen 9 9950X3D CPU | 8-bit | Multimodal.cpp<br>ONNX Runtime | **186 ms**<br>500 ms | **224 MiB**<br>777 MiB | **28**<br>10 |
| NVIDIA RTX 4090 | 32-bit | Multimodal.cpp<br>ONNX Runtime | **131 ms**<br>429 ms | 1,000 MiB<br>**726 MiB** | **41**<br>11 |
| NVIDIA RTX 4090 | 8-bit | Multimodal.cpp<br>ONNX Runtime | **165 ms**<br>429 ms | 920 MiB<br>**726 MiB** | **31**<br>11 |
| Apple M6 Mac CPU | 32-bit | Multimodal.cpp<br>ONNX Runtime | 577 ms<br>**531 ms** | 1.24 GiB<br>**374 MiB** | 7<br>7 |
| Apple M6 Mac CPU | 8-bit | Multimodal.cpp<br>ONNX Runtime | **330 ms**<br>531 ms | 790 MiB<br>**374 MiB** | **19**<br>7 |
