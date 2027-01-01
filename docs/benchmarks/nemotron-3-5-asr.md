# Nemotron 3.5 ASR benchmarks

[All benchmarks](../benchmarks.md) · [How we measured](../benchmarks.md#how-we-measured) · [Run this model](../models/nemotron-asr.md)

![Results of Nemotron 3.5 ASR on each device](nemotron-3-5-asr.png)

## All results

| Device | Setup | Engine | Time to finish | RTF | Peak memory | Real-time users | Cold start |
|---|---|---|---|---|---|---|---|
| EPYC 9V74 CPU | 32-bit | Multimodal.cpp<br>audio.cpp<br>PyTorch | **693 ms**<br>1.47 s<br>1.59 s | –<br>–<br>– | **2.53 GiB**<br>2.85 GiB<br>5.97 GiB | **18**<br>10<br>11 | – |
| Ryzen 9 7950X3D CPU | 16-bit, F16 | Multimodal.cpp<br>audio.cpp | **402 ms**<br>1.06 s | –<br>– | **1.33 GiB**<br>1.71 GiB | **32**<br>14 | – |
| Ryzen 9 9950X CPU | 8-bit | Multimodal.cpp<br>audio.cpp<br>NeMo-⁠Speech.cpp | **306 ms**<br>499 ms<br>681 ms | –<br>–<br>– | **899 MiB**<br>1.28 GiB<br>1.43 GiB | **50**<br>31<br>24 | – |
| NVIDIA RTX 4090 | 32-bit | Multimodal.cpp<br>audio.cpp<br>PyTorch | **31.1 ms**<br>55.2 ms<br>33.3 ms | –<br>–<br>– | **2.94 GiB**<br>3.16 GiB<br>3.50 GiB | **1537**<br>260<br>1010 | – |
| NVIDIA RTX 4090 | 16-bit, F16 | Multimodal.cpp<br>audio.cpp<br>PyTorch | **40.6 ms**<br>73.4 ms<br>55.0 ms | –<br>–<br>– | **1.77 GiB**<br>1.86 GiB<br>2.34 GiB | –<br>142<br>**674** | – |
| NVIDIA RTX 4090 | 16-bit, BF16 | Multimodal.cpp<br>audio.cpp<br>PyTorch | **37.8 ms**<br>66.3 ms<br>54.4 ms | –<br>–<br>– | **1.78 GiB**<br>1.86 GiB<br>2.32 GiB | 293<br>177<br>**1028** | – |
| NVIDIA RTX 4090 | 8-bit | Multimodal.cpp<br>audio.cpp<br>NeMo-⁠Speech.cpp | **47.1 ms**<br>81.3 ms<br>181 ms | –<br>–<br>– | **1.28 GiB**<br>1.50 GiB<br>2.50 GiB | **1033**<br>138<br>95 | **1.1 s**<br>1.8 s<br>2.5 s |
| AMD Radeon RX 7900 XTX | 32-bit | Multimodal.cpp<br>audio.cpp<br>PyTorch | **277 ms**<br>501 ms<br>591 ms | –<br>–<br>– | **2.76 GiB**<br>3.07 GiB<br>3.39 GiB | **250**<br>29<br>132 | **4.6 s**<br>6.4 s<br>53.7 s |
| AMD Radeon RX 7900 XTX | 16-bit, F16 | Multimodal.cpp<br>audio.cpp<br>PyTorch | 181 ms<br>362 ms<br>178 ms | –<br>–<br>– | **1.63 GiB**<br>2.07 GiB<br>2.68 GiB | 87<br>40<br>**296** | **2.1 s**<br>2.8 s<br>57.9 s |
| AMD Radeon RX 7900 XTX | 16-bit, BF16 | Multimodal.cpp<br>audio.cpp<br>PyTorch | 211 ms<br>411 ms<br>**191 ms** | –<br>–<br>– | **1.64 GiB**<br>2.00 GiB<br>2.68 GiB | 72<br>35<br>**274** | **2.5 s**<br>5.4 s<br>64.9 s |
| AMD Radeon RX 7900 XTX | 8-bit | Multimodal.cpp<br>audio.cpp | **211 ms**<br>413 ms | –<br>– | **1.17 GiB**<br>1.56 GiB | **68**<br>34 | **1.8 s**<br>2.8 s |
| Galaxy S25 | 32-bit | Multimodal.cpp<br>audio.cpp<br>NeMo-⁠Speech.cpp | **1.25 s**<br>1.52 s<br>4.36 s | –<br>–<br>– | **2.48 GiB**<br>2.62 GiB<br>3.07 GiB | 6<br>**7**<br>1 | **3.0 s**<br>4.6 s<br>6.0 s |
| Galaxy S25 | 16-bit, F16 | Multimodal.cpp<br>audio.cpp<br>NeMo-⁠Speech.cpp | **785 ms**<br>1.05 s<br>3.96 s | 0.056<br>0.071<br>– | **1.34 GiB**<br>1.59 GiB<br>1.87 GiB | **12**<br>9<br>1 | **1.7 s**<br>2.9 s<br>4.5 s |
| Galaxy S25 | 16-bit, BF16 | Multimodal.cpp<br>audio.cpp<br>NeMo-⁠Speech.cpp | **1.20 s**<br>14.8 s<br>21.9 s | –<br>–<br>– | **1.29 GiB**<br>1.58 GiB<br>1.87 GiB | **7**<br>0<br>0 | **1.6 s**<br>14.5 s<br>23.4 s |
| Galaxy S25 | 8-bit | Multimodal.cpp<br>audio.cpp<br>NeMo-⁠Speech.cpp | **932 ms**<br>1.31 s<br>2.43 s | –<br>–<br>– | **827 MiB**<br>1.12 GiB<br>1.26 GiB | 6<br>**8**<br>2 | **1.2 s**<br>2.2 s<br>2.5 s |
| iPhone 17 Pro | 32-bit | Multimodal.cpp<br>audio.cpp | **378 ms**<br>436 ms | –<br>– | **2.52 GiB**<br>2.87 GiB | 32<br>**33** | **3.4 s**<br>4.6 s |
| iPhone 17 Pro | 16-bit, F16 | Multimodal.cpp<br>audio.cpp | 321 ms<br>**305 ms** | –<br>– | **1.32 GiB**<br>1.68 GiB | 36<br>**51** | **2.2 s**<br>2.4 s |
| iPhone 17 Pro | 16-bit, BF16 | Multimodal.cpp<br>audio.cpp | 340 ms<br>**316 ms** | –<br>– | **1.32 GiB**<br>1.78 GiB | 35<br>**41** | **2.5 s**<br>2.6 s |
| iPhone 17 Pro | 8-bit | Multimodal.cpp<br>audio.cpp | 341 ms<br>**315 ms** | –<br>– | **858 MiB**<br>1.23 GiB | 51<br>51 | 2.3 s<br>**2.1 s** |
| Apple M6 Mac CPU | 32-bit | Multimodal.cpp<br>audio.cpp<br>PyTorch | **385 ms**<br>672 ms<br>423 ms | –<br>–<br>– | **2.63 GiB**<br>3.06 GiB<br>4.20 GiB | – | **1.4 s**<br>2.6 s<br>9.5 s |
| Apple M6 Mac CPU | 16-bit, F16 | Multimodal.cpp<br>audio.cpp<br>PyTorch | 749 ms<br>**647 ms**<br>– | –<br>–<br>– | **1.43 GiB**<br>1.82 GiB<br>– | – | **1.0 s**<br>1.3 s<br>– |
| Apple M6 Mac CPU | 8-bit | Multimodal.cpp<br>audio.cpp<br>NeMo-⁠Speech.cpp | 545 ms<br>539 ms<br>590 ms | –<br>–<br>– | **970 MiB**<br>1.48 GiB<br>1.38 GiB | – | **0.7 s**<br>1.2 s<br>1.7 s |
| Apple M6 Mac GPU | 32-bit | Multimodal.cpp<br>audio.cpp<br>PyTorch | **167 ms**<br>217 ms<br>456 ms | –<br>–<br>– | **2.53 GiB**<br>2.87 GiB<br>8.41 GiB | – | **1.3 s**<br>2.3 s<br>10.3 s |
| Apple M6 Mac GPU | 16-bit, F16 | Multimodal.cpp<br>audio.cpp<br>PyTorch | **139 ms**<br>161 ms<br>346 ms | –<br>–<br>– | **1.33 GiB**<br>1.52 GiB<br>7.40 GiB | – | **0.7 s**<br>1.0 s<br>10.3 s |
| Apple M6 Mac GPU | 16-bit, BF16 | Multimodal.cpp<br>audio.cpp<br>PyTorch | **140 ms**<br>163 ms<br>347 ms | –<br>–<br>– | **1.33 GiB**<br>1.93 GiB<br>7.41 GiB | – | **0.7 s**<br>2.3 s<br>10.3 s |
| Apple M6 Mac GPU | 8-bit | Multimodal.cpp<br>audio.cpp<br>NeMo-⁠Speech.cpp | **134 ms**<br>152 ms<br>175 ms | –<br>–<br>– | 868 MiB<br>1.36 GiB<br>**573 MiB** | – | **0.5 s**<br>1.0 s<br>5.8 s |
