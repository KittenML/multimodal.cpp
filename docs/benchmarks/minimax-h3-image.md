# MiniMax-H3-Image benchmarks

[All benchmarks](../benchmarks.md) · [How we measured](../benchmarks.md#how-we-measured) · [Run this model](../models/minimax-h3.md)

![Results of MiniMax-H3-Image on each device, for every engine](minimax-h3-image.png)

## All results

| Device | Setup | Engine | Time to finish | Peak memory | Real-time users | Cold start |
|---|---|---|---|---|---|---|
| EPYC CPU, 64 cores | 1024x1024, 16-bit | Multimodal.cpp<br>PyTorch | **186 s**<br>830 s | **110 GiB**<br>127 GiB | 0<br>0 | – |
| NVIDIA RTX 5090 | 512x512, 16-bit | Multimodal.cpp<br>stable-⁠diffusion.cpp | **4.02 s**<br>6.42 s | **29.8 GiB**<br>30.7 GiB | – | – |
| NVIDIA RTX 5090 | 1024x1024, 16-bit | Multimodal.cpp<br>stable-⁠diffusion.cpp<br>PyTorch | **4.89 s**<br>7.00 s<br>– | 30.0 GiB<br>30.9 GiB<br>**9.17 GiB** | **6**<br>4<br>– | **22.9 s**<br>25.2 s<br>– |
| NVIDIA RTX 5090 | 2048x2048, 16-bit | Multimodal.cpp<br>stable-⁠diffusion.cpp<br>PyTorch | 12.3 s<br>**10.9 s**<br>– | 30.2 GiB<br>30.9 GiB<br>**10.2 GiB** | 2<br>2<br>– | – |
| NVIDIA RTX 5090 | 512x512, 8-bit | Multimodal.cpp<br>stable-⁠diffusion.cpp | 3.09 s<br>**1.48 s** | 21.0 GiB<br>**20.4 GiB** | – | – |
| NVIDIA RTX 5090 | 1024x1024, 8-bit | Multimodal.cpp<br>stable-⁠diffusion.cpp | 4.34 s<br>**2.24 s** | 21.3 GiB<br>**20.5 GiB** | 6<br>**13** | 15.4 s<br>**7.9 s** |
| NVIDIA RTX 5090 | 2048x2048, 8-bit | Multimodal.cpp<br>stable-⁠diffusion.cpp | 11.0 s<br>**5.84 s** | 22.4 GiB<br>**21.1 GiB** | – | – |
| NVIDIA RTX 4090 | 1024x1024, 16-bit | Multimodal.cpp<br>stable-⁠diffusion.cpp<br>PyTorch | **8.16 s**<br>16.3 s<br>56.3 s | 22.7 GiB<br>22.7 GiB<br>**9.01 GiB** | **3**<br>1<br>0 | **54.6 s**<br>80.9 s<br>106 s |
| NVIDIA RTX 4090 | 512x512, 8-bit | Multimodal.cpp<br>stable-⁠diffusion.cpp | 3.46 s<br>**3.33 s** | 20.9 GiB<br>**20.2 GiB** | – | – |
| NVIDIA RTX 4090 | 1024x1024, 8-bit | Multimodal.cpp<br>stable-⁠diffusion.cpp | 4.75 s<br>**4.49 s** | 21.2 GiB<br>**20.4 GiB** | 6<br>6 | 23.1 s<br>**15.6 s** |
| NVIDIA RTX 4090 | 2048x2048, 8-bit | Multimodal.cpp<br>stable-⁠diffusion.cpp | 13.1 s<br>**9.97 s** | 22.2 GiB<br>**21.4 GiB** | 2<br>2 | – |
