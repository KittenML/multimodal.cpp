# Nemotron 3.5 ASR benchmarks

[All benchmarks](../benchmarks.md) · [How we measured](../benchmarks.md#how-we-measured) · [Run this model](../models/nemotron-asr.md)

![Results of Nemotron 3.5 ASR on each device, for every engine](nemotron-3-5-asr.png)

## All results

| Device | Setup | Engine | Time to finish | Peak memory | Real-time users | Cold start |
|---|---|---|---|---|---|---|
| EPYC 9V74 CPU | 32-bit | Multimodal.cpp<br>audio.cpp<br>PyTorch | **693 ms**<br>1.47 s<br>1.59 s | **2.53 GiB**<br>2.85 GiB<br>5.97 GiB | **18**<br>10<br>11 | – |
| Ryzen 9 7950X3D CPU | 16-bit, F16 | Multimodal.cpp<br>audio.cpp | **402 ms**<br>1.06 s | **1.33 GiB**<br>1.71 GiB | **32**<br>14 | – |
| Ryzen 9 9950X CPU | 8-bit | Multimodal.cpp<br>audio.cpp<br>NeMo-⁠Speech.cpp | **306 ms**<br>499 ms<br>681 ms | **899 MiB**<br>1.28 GiB<br>1.43 GiB | **50**<br>31<br>24 | – |
| NVIDIA RTX 4090 | 32-bit | Multimodal.cpp<br>audio.cpp<br>PyTorch | **46.0 ms**<br>89.0 ms<br>57.0 ms | 2.94 GiB<br>2.98 GiB<br>3.75 GiB | 337<br>121<br>**664** | – |
| NVIDIA RTX 4090 | 16-bit, F16 | Multimodal.cpp<br>audio.cpp<br>PyTorch | **40.6 ms**<br>73.4 ms<br>55.0 ms | **1.77 GiB**<br>1.86 GiB<br>2.34 GiB | –<br>142<br>**674** | – |
| NVIDIA RTX 4090 | 16-bit, BF16 | Multimodal.cpp<br>audio.cpp<br>PyTorch | **37.8 ms**<br>66.3 ms<br>54.4 ms | **1.78 GiB**<br>1.86 GiB<br>2.32 GiB | 293<br>177<br>**1028** | – |
| NVIDIA RTX 4090 | 8-bit | Multimodal.cpp<br>audio.cpp<br>NeMo-⁠Speech.cpp | **47.1 ms**<br>81.3 ms<br>181 ms | **1.28 GiB**<br>1.50 GiB<br>2.50 GiB | **1033**<br>138<br>95 | **1.1 s**<br>1.8 s<br>2.5 s |
| Galaxy S25 | 32-bit | Multimodal.cpp<br>audio.cpp<br>NeMo-⁠Speech.cpp | **1.22 s**<br>2.99 s<br>4.36 s | **2.49 GiB**<br>2.63 GiB<br>3.07 GiB | **7**<br>3<br>1 | **3.4 s**<br>5.9 s<br>6.0 s |
| Galaxy S25 | 16-bit, F16 | Multimodal.cpp<br>audio.cpp<br>NeMo-⁠Speech.cpp | **1.13 s**<br>1.55 s<br>3.96 s | **1.29 GiB**<br>1.49 GiB<br>1.87 GiB | 7<br>7<br>1 | **1.6 s**<br>3.0 s<br>4.5 s |
| Galaxy S25 | 16-bit, BF16 | Multimodal.cpp<br>audio.cpp<br>NeMo-⁠Speech.cpp | 14.5 s<br>**12.8 s**<br>21.9 s | **1.29 GiB**<br>1.59 GiB<br>1.87 GiB | 0<br>0<br>0 | **10.2 s**<br>14.9 s<br>23.4 s |
| Galaxy S25 | 8-bit | Multimodal.cpp<br>audio.cpp<br>NeMo-⁠Speech.cpp | **907 ms**<br>1.52 s<br>2.43 s | **828 MiB**<br>1.13 GiB<br>1.26 GiB | **11**<br>7<br>2 | **1.0 s**<br>2.4 s<br>2.5 s |
| iPhone 17 Pro | 32-bit | Multimodal.cpp<br>audio.cpp | **378 ms**<br>436 ms | **2.52 GiB**<br>2.87 GiB | 32<br>**33** | **3.4 s**<br>4.6 s |
| iPhone 17 Pro | 16-bit, F16 | Multimodal.cpp<br>audio.cpp | 321 ms<br>**305 ms** | **1.32 GiB**<br>1.68 GiB | 36<br>**51** | **2.2 s**<br>2.4 s |
| iPhone 17 Pro | 16-bit, BF16 | Multimodal.cpp<br>audio.cpp | 340 ms<br>**316 ms** | **1.32 GiB**<br>1.78 GiB | 35<br>**41** | **2.5 s**<br>2.6 s |
| iPhone 17 Pro | 8-bit | Multimodal.cpp<br>audio.cpp | 341 ms<br>**315 ms** | **858 MiB**<br>1.35 GiB | 36<br>**41** | 2.3 s<br>**2.2 s** |
