# Qwen Image 2.1 benchmarks

[All benchmarks](../benchmarks.md) · [How we measured](../benchmarks.md#how-we-measured) · [Run this model](../models/qwen-image.md)

![Results of Qwen Image 2.1 on each device, for every engine](qwen-image-2-1.png)

## All results

| Device | Setup | Engine | Time to finish | Peak memory | Real-time users | Cold start |
|---|---|---|---|---|---|---|
| Xeon 8573C CPU, 4 cores | 256x256, 16-bit | Multimodal.cpp<br>stable-⁠diffusion.cpp<br>PyTorch | **12.3 s**<br>113 s<br>16.2 s | **15.6 GiB**<br>28.7 GiB<br>29.6 GiB | 1<br>0<br>1 | **99.9 s**<br>202 s<br>130 s |
| EPYC 9V45 CPU, 8 cores | 256x256, 16-bit | Multimodal.cpp<br>stable-⁠diffusion.cpp<br>PyTorch | **17.0 s**<br>41.1 s<br>17.4 s | **15.6 GiB**<br>28.5 GiB<br>29.4 GiB | 1<br>0<br>1 | **104 s**<br>126 s<br>123 s |
| NVIDIA RTX 5090 | 512x512, 16-bit | Multimodal.cpp<br>stable-⁠diffusion.cpp<br>PyTorch | 1.71 s<br>**1.49 s**<br>1.88 s | **16.6 GiB**<br>29.5 GiB<br>19.0 GiB | **25**<br>17<br>20 | – |
| NVIDIA RTX 5090 | 512x512 editing, 16-bit | Multimodal.cpp<br>stable-⁠diffusion.cpp<br>PyTorch | 1.95 s<br>1.94 s<br>2.09 s | **19.0 GiB**<br>30.3 GiB<br>20.1 GiB | 15<br>15<br>– | – |
| NVIDIA RTX 5090 | 1024x1024, 16-bit | Multimodal.cpp<br>stable-⁠diffusion.cpp<br>PyTorch | **4.00 s**<br>5.65 s<br>5.10 s | **17.1 GiB**<br>30.7 GiB<br>23.6 GiB | **8**<br>5<br>5 | **27.9 s**<br>57.0 s<br>189 s |
| NVIDIA RTX 5090 | 1024x1024 editing, 16-bit | Multimodal.cpp<br>stable-⁠diffusion.cpp<br>PyTorch | **5.28 s**<br>7.49 s<br>6.42 s | **21.1 GiB**<br>30.4 GiB<br>28.8 GiB | – | – |
| NVIDIA RTX 4090 | 512x512, 16-bit | Multimodal.cpp<br>stable-⁠diffusion.cpp<br>PyTorch | **1.89 s**<br>2.96 s<br>2.12 s | **16.5 GiB**<br>23.1 GiB<br>18.8 GiB | **24**<br>10<br>16 | – |
| NVIDIA RTX 4090 | 1024x1024, 16-bit | Multimodal.cpp<br>stable-⁠diffusion.cpp<br>PyTorch | **5.67 s**<br>8.41 s<br>6.76 s | **16.9 GiB**<br>23.5 GiB<br>23.3 GiB | **5**<br>3<br>4 | **12.9 s**<br>26.3 s<br>58.6 s |
| AMD Radeon RX 7900 XTX | 512x512, 16-bit | Multimodal.cpp<br>stable-⁠diffusion.cpp<br>PyTorch | **4.23 s**<br>9.29 s<br>5.44 s | **16.6 GiB**<br>23.1 GiB<br>20.3 GiB | 6<br>3<br>6 | **20.7 s**<br>30.5 s<br>52.5 s |
| AMD Radeon RX 7900 XTX | 1024x1024, 16-bit | Multimodal.cpp<br>stable-⁠diffusion.cpp<br>PyTorch | **13.2 s**<br>33.3 s<br>17.5 s | 17.1 GiB<br>23.2 GiB<br>16.7 GiB | **2**<br>0<br>1 | **29.6 s**<br>56.1 s<br>148 s |
| AMD Radeon RX 9070 XT | 512x512, 16-bit | Multimodal.cpp<br>stable-⁠diffusion.cpp | **3.21 s**<br>9.22 s | **12.6 GiB**<br>14.5 GiB | **8+**<br>3 | **17.7 s**<br>27.2 s |
| AMD Radeon RX 9070 XT | 1024x1024, 16-bit | Multimodal.cpp<br>stable-⁠diffusion.cpp | **10.5 s**<br>19.8 s | **13.0 GiB**<br>14.6 GiB | **2**<br>1 | **26.7 s**<br>40.4 s |
| Galaxy S25 | 512x512, 4-bit | Multimodal.cpp<br>stable-⁠diffusion.cpp | 990 s<br>**968 s** | **6.51 GiB**<br>7.55 GiB | 0<br>0 | 990 s<br>**968 s** |
| Apple M6 Mac CPU | 128x128, 8-bit | Multimodal.cpp<br>stable-⁠diffusion.cpp | **26.5 s**<br>94.0 s | 11.7 GiB<br>**8.02 GiB** | – | – |
| Apple M6 Mac CPU | 128x128, 4-bit | Multimodal.cpp<br>stable-⁠diffusion.cpp | **23.5 s**<br>85.2 s | 11.5 GiB<br>**7.93 GiB** | – | – |
| Apple M6 Mac GPU | 128x128, 4-bit | Multimodal.cpp<br>stable-⁠diffusion.cpp | 18.4 s<br>**17.4 s** | – | 1<br>1 | **18.6 s**<br>25.8 s |
