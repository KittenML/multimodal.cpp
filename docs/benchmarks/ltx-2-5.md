# LTX-2.5 benchmarks

[All benchmarks](../benchmarks.md) · [How we measured](../benchmarks.md#how-we-measured) · [Run this model](../models/ltx.md)

![Results of LTX-2.5 on each device, for every engine](ltx-2-5.png)

## All results

| Device | Setup | Engine | Time to finish | Peak memory | Real-time users | Cold start |
|---|---|---|---|---|---|---|
| NVIDIA RTX 4090 | 768x448, 49 frames, 8-bit | Multimodal.cpp<br>stable-⁠diffusion.cpp<br>PyTorch | **20.6 s**<br>28.0 s<br>– | 20.7 GiB<br>22.5 GiB<br>**9.02 GiB** | 0<br>0<br>0 | **34.0 s**<br>42.7 s<br>– |
| NVIDIA RTX 5090 | 768x448, 49 frames, 8-bit | Multimodal.cpp<br>stable-⁠diffusion.cpp | **14.5 s**<br>22.7 s | **20.9 GiB**<br>22.6 GiB | 0<br>0 | 38.1 s<br>**34.4 s** |
| NVIDIA RTX 3060 | 768x448, 49 frames, 4-bit | Multimodal.cpp<br>stable-⁠diffusion.cpp | **87.3 s**<br>129 s | **4.77 GiB**<br>11.1 GiB | 0<br>0 | 101 s<br>– |
| NVIDIA RTX PRO 6000 | 768x448, 49 frames, 16-bit | Multimodal.cpp<br>PyTorch | **11.3 s**<br>12.9 s | 72.9 GiB<br>**68.8 GiB** | 0<br>0 | **28.7 s**<br>38.2 s |
| NVIDIA RTX PRO 6000 | 768x448, 121 frames, 16-bit | Multimodal.cpp<br>PyTorch | 25.9 s<br>26.0 s | 87.1 GiB<br>**68.8 GiB** | 0<br>0 | – |
| NVIDIA H100 | 768x448, 49 frames, 16-bit | Multimodal.cpp<br>PyTorch | **6.37 s**<br>7.61 s | **64.4 GiB**<br>68.8 GiB | 0<br>0 | **47.5 s**<br>65.7 s |
| NVIDIA H100 | 768x448, 121 frames, 16-bit | Multimodal.cpp<br>PyTorch | **14.8 s**<br>15.5 s | **64.4 GiB**<br>68.8 GiB | 0<br>0 | – |
| NVIDIA L40S | 768x448, 49 frames, 16-bit | Multimodal.cpp<br>stable-⁠diffusion.cpp<br>PyTorch | **26.1 s**<br>32.7 s<br>29.6 s | 37.6 GiB<br>43.9 GiB<br>37.0 GiB | 0<br>0<br>0 | – |
| AMD Instinct MI350X | 768x448, 49 frames, 16-bit | Multimodal.cpp<br>PyTorch | 16.0 s<br>**11.4 s** | 73.6 GiB<br>**40.8 GiB** | 0<br>0 | – |
| AMD Radeon RX 9070 XT | 768x448, 49 frames, 4-bit | Multimodal.cpp<br>stable-⁠diffusion.cpp | **43.9 s**<br>60.9 s | **13.3 GiB**<br>14.9 GiB | 0<br>0 | **57.8 s**<br>70.9 s |
| Apple M6 Mac GPU | 768x448, 49 frames, 4-bit | Multimodal.cpp<br>stable-⁠diffusion.cpp | 1,858 s<br>**1,147 s** | – | – | – |
