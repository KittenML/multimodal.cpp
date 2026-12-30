# VieNeu V3 Turbo benchmarks

[All benchmarks](../benchmarks.md) · [How we measured](../benchmarks.md#how-we-measured) · [Run this model](../models/vieneu.md)

![Results of VieNeu V3 Turbo on each device](vieneu-v3-turbo.png)

## All results

| Device | Setup | Engine | Time to finish | Peak memory | Real-time users |
|---|---|---|---|---|---|
| Ryzen 7 7700X CPU | 16-bit, BF16 | Multimodal.cpp<br>audio.cpp<br>PyTorch | **666 ms**<br>923 ms<br>3.94 s | 1.80 GiB<br>**689 MiB**<br>1.75 GiB | **5**<br>4<br>1 |
| Ryzen 7 7700X CPU | 8-bit | Multimodal.cpp<br>audio.cpp<br>Original ONNX app | **655 ms**<br>765 ms<br>2.43 s | 1.79 GiB<br>**554 MiB**<br>954 MiB | 5<br>5<br>1 |
| NVIDIA RTX 4090 | 16-bit, BF16 | Multimodal.cpp<br>audio.cpp<br>PyTorch | **153 ms**<br>269 ms<br>486 ms | 3.54 GiB<br>**923 MiB**<br>1.58 GiB | **200**<br>15<br>46 |
| AMD Radeon RX 7900 XTX | 16-bit, BF16 | Multimodal.cpp<br>audio.cpp<br>PyTorch | **278 ms**<br>1.02 s<br>933 ms | 3.16 GiB<br>**865 MiB**<br>1.52 GiB | **288**<br>3<br>25 |
| Galaxy S25 | 8-bit | Multimodal.cpp<br>audio.cpp | **701 ms**<br>1.26 s | 518 MiB<br>528 MiB | – |
| Apple M6 Mac CPU | 16-bit, BF16 | Multimodal.cpp<br>audio.cpp<br>PyTorch | **474 ms**<br>4.01 s<br>1.16 s | **527 MiB**<br>696 MiB<br>1.27 GiB | **7**<br>1<br>3 |
| Apple M6 Mac CPU | 8-bit | Multimodal.cpp<br>audio.cpp<br>Original ONNX app | **428 ms**<br>644 ms<br>621 ms | **515 MiB**<br>575 MiB<br>994 MiB | **8**<br>5<br>5 |
