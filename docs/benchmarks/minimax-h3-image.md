# MiniMax-H3-Image benchmarks

[All benchmarks](../benchmarks.md) · [How we measured](../benchmarks.md#how-we-measured) · [Run this model](../models/minimax-h3.md)

![Results of MiniMax-H3-Image on each device, for every engine](minimax-h3-image.png)

## All results

| Device | Setup | Engine | Time to finish | Peak memory | Real-time users | Cold start |
|---|---|---|---|---|---|---|
| EPYC CPU, 64 cores | 1024x1024, 16-bit | Multimodal.cpp<br>stable-⁠diffusion.cpp<br>PyTorch | **157 s**<br>324 s<br>942 s | 85.7 GiB<br>85.6 GiB<br>124 GiB | 0<br>0<br>0 | **221 s**<br>343 s<br>943 s |
| NVIDIA RTX 5090 | 512x512, 16-bit | Multimodal.cpp<br>stable-⁠diffusion.cpp | **3.59 s**<br>6.43 s | **29.8 GiB**<br>30.7 GiB | – | – |
| NVIDIA RTX 5090 | 1024x1024, 16-bit | Multimodal.cpp<br>stable-⁠diffusion.cpp<br>PyTorch | **3.78 s**<br>7.02 s<br>49.0 s | 30.0 GiB<br>30.9 GiB<br>**10.2 GiB** | **7**<br>4<br>– | **22.4 s**<br>25.2 s<br>64.8 s |
| NVIDIA RTX 5090 | 2048x2048, 16-bit | Multimodal.cpp<br>stable-⁠diffusion.cpp<br>PyTorch | **7.87 s**<br>10.9 s<br>51.0 s | 30.3 GiB<br>30.9 GiB<br>**10.2 GiB** | 2<br>2<br>– | – |
| NVIDIA RTX 5090 | 512x512, 8-bit | Multimodal.cpp<br>stable-⁠diffusion.cpp | 2.73 s<br>**1.47 s** | 20.9 GiB<br>**20.4 GiB** | – | – |
| NVIDIA RTX 5090 | 1024x1024, 8-bit | Multimodal.cpp<br>stable-⁠diffusion.cpp | 3.21 s<br>**2.23 s** | 21.1 GiB<br>**20.5 GiB** | 9<br>**13** | 12.2 s<br>**8.9 s** |
| NVIDIA RTX 5090 | 2048x2048, 8-bit | Multimodal.cpp<br>stable-⁠diffusion.cpp | 5.89 s<br>5.84 s | 21.8 GiB<br>**21.1 GiB** | – | – |
| NVIDIA RTX 4090 | 1024x1024, 16-bit | Multimodal.cpp<br>stable-⁠diffusion.cpp<br>PyTorch | **6.89 s**<br>14.1 s<br>37.0 s | 22.5 GiB<br>22.8 GiB<br>**10.0 GiB** | **3**<br>1<br>0 | **34.0 s**<br>64.3 s<br>85.0 s |
| NVIDIA RTX 4090 | 512x512, 8-bit | Multimodal.cpp<br>stable-⁠diffusion.cpp | **2.65 s**<br>3.01 s | 20.8 GiB<br>**20.2 GiB** | – | – |
| NVIDIA RTX 4090 | 1024x1024, 8-bit | Multimodal.cpp<br>stable-⁠diffusion.cpp | **3.26 s**<br>4.15 s | 21.0 GiB<br>**20.4 GiB** | 6<br>6 | 19.4 s<br>**16.4 s** |
| NVIDIA RTX 4090 | 2048x2048, 8-bit | Multimodal.cpp<br>stable-⁠diffusion.cpp | **6.87 s**<br>9.39 s | 21.7 GiB<br>**21.0 GiB** | 2<br>2 | – |
| AMD Radeon RX 7900 XTX | 1024x1024, 16-bit | Multimodal.cpp<br>stable-⁠diffusion.cpp<br>PyTorch | **38.7 s**<br>47.9 s<br>275 s | 21.3 GiB<br>23.4 GiB<br>**8.92 GiB** | 0<br>0<br>0 | **77.3 s**<br>104 s<br>308 s |
