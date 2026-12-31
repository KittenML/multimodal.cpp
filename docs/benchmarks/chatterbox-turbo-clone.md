# Chatterbox Turbo Clone benchmarks

[All benchmarks](../benchmarks.md) · [How we measured](../benchmarks.md#how-we-measured) · [Run this model](../models/chatterbox-turbo.md)

![Results of Chatterbox Turbo Clone on each device](chatterbox-turbo-clone.png)

## All results

| Device | Setup | Engine | Time to finish | Peak memory | Real-time users |
|---|---|---|---|---|---|
| Ryzen 9 5950X CPU | 32-bit | Multimodal.cpp<br>PyTorch | **11.6 s**<br>11.9 s | **5.68 GiB**<br>7.23 GiB | 0<br>0 |
| Ryzen 9 5950X CPU | 16-bit, BF16 | Multimodal.cpp | 9.52 s | 4.82 GiB | – |
| Ryzen 9 5950X CPU | 16-bit, FP16 | Multimodal.cpp | 9.12 s | 4.98 GiB | – |
| Ryzen 9 5950X CPU | 8-bit | Multimodal.cpp | 7.43 s | 4.35 GiB | – |
| Ryzen 9 5950X CPU | 4-bit | Multimodal.cpp | 7.30 s | 3.93 GiB | – |
| NVIDIA RTX 4090 | 32-bit | Multimodal.cpp<br>PyTorch | **1.11 s**<br>1.64 s | 5.63 GiB<br>**4.13 GiB** | **3**<br>2 |
| NVIDIA RTX 4090 | 16-bit, BF16 | Multimodal.cpp | 1.06 s | 4.80 GiB | – |
| NVIDIA RTX 4090 | 16-bit, FP16 | Multimodal.cpp | 1.04 s | 4.79 GiB | – |
| NVIDIA RTX 4090 | 8-bit | Multimodal.cpp | 948 ms | 4.60 GiB | – |
| NVIDIA RTX 4090 | 4-bit | Multimodal.cpp | 953 ms | 4.39 GiB | – |
| Apple M6 Mac CPU | 32-bit | Multimodal.cpp<br>PyTorch | 6.07 s<br>**4.58 s** | 5.28 GiB<br>**4.62 GiB** | 0<br>0 |
| Apple M6 Mac CPU | 16-bit, BF16 | Multimodal.cpp | 5.37 s | 4.54 GiB | – |
| Apple M6 Mac CPU | 16-bit, FP16 | Multimodal.cpp | 4.98 s | 4.41 GiB | – |
| Apple M6 Mac CPU | 8-bit | Multimodal.cpp | 4.54 s | 3.71 GiB | – |
| Apple M6 Mac CPU | 4-bit | Multimodal.cpp | 5.10 s | 3.83 GiB | – |
