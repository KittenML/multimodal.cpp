# KittenTTS Nano 0.8 benchmarks

[All benchmarks](../benchmarks.md) · [How we measured](../benchmarks.md#how-we-measured) · [Run this model](../models/kittentts.md)

![Results of KittenTTS Nano 0.8 on each device](kittentts-nano-0-8.png)

## All results

| Device | Setup | Engine | Time to finish | RTF | Peak memory | Real-time users |
|---|---|---|---|---|---|---|
| Ryzen 9 9950X CPU | 32-bit | Multimodal.cpp<br>ONNX Runtime | **266 ms**<br>498 ms | –<br>– | **166 MiB**<br>774 MiB | **20**<br>10 |
| Ryzen 9 9950X CPU | 8-bit | Multimodal.cpp<br>ONNX Runtime | **160 ms**<br>514 ms | 0.0070<br>0.024 | **184 MiB**<br>797 MiB | **33**<br>10 |
| NVIDIA RTX 4090 | 32-bit | Multimodal.cpp<br>ONNX Runtime | **135 ms**<br>218 ms | –<br>– | 892 MiB<br>**716 MiB** | **41**<br>25 |
| NVIDIA RTX 4090 | 8-bit | Multimodal.cpp<br>ONNX Runtime | **164 ms**<br>412 ms | –<br>– | 1.09 GiB<br>**724 MiB** | **31**<br>12 |
| Apple M6 Mac CPU | 32-bit | Multimodal.cpp<br>ONNX Runtime | **526 ms**<br>811 ms | 0.024<br>0.036 | 1.40 GiB<br>**306 MiB** | **8**<br>6 |
| Apple M6 Mac CPU | 8-bit | Multimodal.cpp<br>ONNX Runtime | **291 ms**<br>572 ms | 0.013<br>0.025 | 917 MiB<br>**373 MiB** | **26**<br>8 |
