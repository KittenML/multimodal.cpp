# KittenTTS 2 Mini benchmarks

[All benchmarks](../benchmarks.md) · [How we measured](../benchmarks.md#how-we-measured) · [Run this model](../models/kittentts.md)

![Results of KittenTTS 2 Mini on each device](kittentts-2-mini.png)

## All results

| Device | Setup | Engine | Time to finish | Peak memory | Real-time users |
|---|---|---|---|---|---|
| Ryzen 9 7950X3D CPU | 32-bit | Multimodal.cpp<br>audio.cpp<br>PyTorch | **678 ms**<br>3.00 s<br>2.13 s | **770 MiB**<br>1.54 GiB<br>5.83 GiB | **6**<br>1<br>2 |
| Ryzen 9 7950X3D CPU | 8-bit | Multimodal.cpp<br>audio.cpp<br>ONNX Runtime | **680 ms**<br>2.98 s<br>2.78 s | **792 MiB**<br>1.47 GiB<br>1.50 GiB | **6**<br>1<br>– |
| Ryzen 9 7950X3D CPU | 4-bit | Multimodal.cpp<br>ONNX Runtime | **679 ms**<br>3.03 s | **808 MiB**<br>1.49 GiB | 6<br>– |
| NVIDIA RTX 4090 | 32-bit | Multimodal.cpp<br>audio.cpp<br>PyTorch | **46.7 ms**<br>230 ms<br>88.3 ms | **1.43 GiB**<br>1.99 GiB<br>1.58 GiB | **95**<br>15<br>36 |
| NVIDIA RTX 4090 | 8-bit | Multimodal.cpp<br>audio.cpp | **47.0 ms**<br>225 ms | **1.45 GiB**<br>2.02 GiB | **95**<br>15 |
| NVIDIA RTX 4090 | 4-bit | Multimodal.cpp | 48.0 ms | 1.45 GiB | 98 |
| Galaxy S25 | 8-bit | Multimodal.cpp<br>audio.cpp | **2.69 s**<br>4.44 s | **413 MiB**<br>642 MiB | – |
