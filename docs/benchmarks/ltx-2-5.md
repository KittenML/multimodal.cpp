# LTX-2.5 benchmarks

[All benchmarks](../benchmarks.md) · [How we measured](../benchmarks.md#how-we-measured) · [Run this model](../models/ltx.md)

![Results of LTX-2.5 on each device, for every engine](ltx-2-5.png)

## All results

| Device | Setup | Engine | Time to finish | RTF | Peak memory | Real-time users | Cold start |
|---|---|---|---|---|---|---|---|
| Ryzen 9 7950X CPU, 16 cores | 768x448, 9 frames, 16-bit | Multimodal.cpp<br>stable-⁠diffusion.cpp<br>PyTorch | 238 s<br>346 s<br>**133 s** | –<br>–<br>– | 46.5 GiB<br>69.3 GiB<br>**40.2 GiB** | 0<br>0<br>0 | 261 s<br>389 s<br>**157 s** |
| Ryzen 9 7950X CPU, 16 cores | 768x448, 9 frames, 8-bit | Multimodal.cpp<br>stable-⁠diffusion.cpp | **233 s**<br>338 s | –<br>– | **24.8 GiB**<br>40.9 GiB | 0<br>0 | **249 s**<br>374 s |
| NVIDIA RTX 4090 | 768x448, 49 frames, 8-bit | Multimodal.cpp<br>stable-⁠diffusion.cpp<br>PyTorch | **15.3 s**<br>26.9 s<br>– | –<br>–<br>– | 14.3 GiB<br>21.4 GiB<br>**9.02 GiB** | 0<br>0<br>0 | **27.5 s**<br>41.9 s<br>– |
| NVIDIA RTX 5090 | 768x448, 49 frames, 8-bit | Multimodal.cpp<br>stable-⁠diffusion.cpp | **14.5 s**<br>22.7 s | –<br>– | **20.9 GiB**<br>22.6 GiB | 0<br>0 | 38.1 s<br>**34.4 s** |
| NVIDIA RTX 3060 | 768x448, 49 frames, 4-bit | Multimodal.cpp<br>stable-⁠diffusion.cpp | **87.3 s**<br>129 s | –<br>– | **4.77 GiB**<br>11.1 GiB | 0<br>0 | 101 s<br>– |
| NVIDIA RTX PRO 6000 | 768x448, 49 frames, 16-bit | Multimodal.cpp<br>PyTorch | **9.69 s**<br>11.4 s | –<br>– | **63.5 GiB**<br>68.8 GiB | 0<br>0 | **28.7 s**<br>38.2 s |
| NVIDIA RTX PRO 6000 | 768x448, 121 frames, 16-bit | Multimodal.cpp<br>PyTorch | 25.9 s<br>26.0 s | –<br>– | 87.1 GiB<br>**68.8 GiB** | 0<br>0 | – |
| NVIDIA H100 | 768x448, 49 frames, 16-bit | Multimodal.cpp<br>PyTorch | **6.50 s**<br>7.57 s | –<br>– | **63.6 GiB**<br>68.8 GiB | 0<br>0 | **47.5 s**<br>65.7 s |
| NVIDIA H100 | 768x448, 121 frames, 16-bit | Multimodal.cpp<br>PyTorch | **14.8 s**<br>15.5 s | –<br>– | **64.4 GiB**<br>68.8 GiB | 0<br>0 | – |
| NVIDIA L40S | 768x448, 49 frames, 16-bit | Multimodal.cpp<br>stable-⁠diffusion.cpp<br>PyTorch | **19.7 s**<br>33.4 s<br>25.7 s | –<br>–<br>– | 37.2 GiB<br>44.1 GiB<br>36.7 GiB | 0<br>0<br>0 | – |
| AMD Instinct MI350X | 768x448, 49 frames, 16-bit | Multimodal.cpp<br>PyTorch | 16.0 s<br>**11.4 s** | –<br>– | 73.6 GiB<br>**40.8 GiB** | 0<br>0 | – |
| AMD Radeon RX 9070 XT | 768x448, 49 frames, 4-bit | Multimodal.cpp<br>stable-⁠diffusion.cpp | **43.9 s**<br>60.9 s | –<br>– | **13.3 GiB**<br>14.9 GiB | 0<br>0 | **57.8 s**<br>70.9 s |
| Apple M6 Mac GPU | 768x448, 49 frames, 4-bit | Multimodal.cpp<br>stable-⁠diffusion.cpp | 1,858 s<br>**1,147 s** | –<br>– | – | – | – |
