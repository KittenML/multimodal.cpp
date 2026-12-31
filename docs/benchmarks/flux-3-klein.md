# FLUX.3 Klein benchmarks

[All benchmarks](../benchmarks.md) · [How we measured](../benchmarks.md#how-we-measured) · [Run this model](../models/flux.md)

![Results of FLUX.3 Klein on each device, for every engine](flux-3-klein.png)

## All results

| Device | Setup | Engine | Time to finish | Peak memory | Real-time users | Cold start |
|---|---|---|---|---|---|---|
| EPYC 9V45 CPU, 8 cores | 256x256, 16-bit | Multimodal.cpp<br>stable-⁠diffusion.cpp<br>PyTorch | **16.8 s**<br>28.4 s<br>18.2 s | **11.1 GiB**<br>17.5 GiB<br>18.2 GiB | 1<br>1<br>1 | **67.6 s**<br>82.7 s<br>86.2 s |
| NVIDIA RTX 5090 | 512x512, 16-bit | Multimodal.cpp<br>stable-⁠diffusion.cpp<br>PyTorch | **937 ms**<br>1.41 s<br>1.07 s | **12.1 GiB**<br>17.4 GiB<br>20.6 GiB | 23<br>23<br>**32** | **4.9 s**<br>5.3 s<br>21.9 s |
| NVIDIA RTX 5090 | 1024x1024, 16-bit | Multimodal.cpp<br>stable-⁠diffusion.cpp<br>PyTorch | **3.29 s**<br>4.44 s<br>3.66 s | **14.5 GiB**<br>19.8 GiB<br>23.9 GiB | **9+**<br>6<br>8 | 15.2 s<br>**14.3 s**<br>49.2 s |
| NVIDIA RTX 4090 | 512x512, 16-bit | Multimodal.cpp<br>stable-⁠diffusion.cpp<br>PyTorch | 1.42 s<br>1.95 s<br>**1.26 s** | **12.0 GiB**<br>17.2 GiB<br>20.4 GiB | 20+<br>15<br>**23+** | **4.6 s**<br>5.8 s<br>26.4 s |
| NVIDIA RTX 4090 | 1024x1024, 16-bit | Multimodal.cpp<br>stable-⁠diffusion.cpp<br>PyTorch | **4.80 s**<br>6.35 s<br>4.91 s | **14.2 GiB**<br>19.7 GiB<br>23.0 GiB | 6<br>4<br>6 | **7.6 s**<br>9.9 s<br>28.0 s |
| AMD Radeon RX 7900 XTX | 512x512, 16-bit | Multimodal.cpp<br>stable-⁠diffusion.cpp | **2.84 s**<br>3.41 s | **11.7 GiB**<br>17.3 GiB | **10**<br>8 | 14.0 s<br>**11.7 s** |
| AMD Radeon RX 7900 XTX | 1024x1024, 16-bit | Multimodal.cpp<br>stable-⁠diffusion.cpp | **10.3 s**<br>14.4 s | **14.8 GiB**<br>20.0 GiB | 2<br>2 | 32.1 s<br>**29.3 s** |
| AMD Radeon RX 9070 XT | 512x512, 16-bit | Multimodal.cpp<br>stable-⁠diffusion.cpp<br>PyTorch | 2.15 s<br>3.62 s<br>2.13 s | **12.1 GiB**<br>14.6 GiB<br>– | 13<br>8<br>**14** | 14.5 s<br>**12.4 s**<br>– |
| AMD Radeon RX 9070 XT | 1024x1024, 16-bit | Multimodal.cpp<br>stable-⁠diffusion.cpp<br>PyTorch | **7.65 s**<br>10.9 s<br>8.91 s | 11.9 GiB<br>15.2 GiB<br>12.0 GiB | 3<br>2<br>**3+** | 22.4 s<br>**18.5 s**<br>52.7 s |
| Galaxy S25 | 512x512, 4-bit | Multimodal.cpp<br>stable-⁠diffusion.cpp | **473 s**<br>693 s | **4.38 GiB**<br>5.53 GiB | 0<br>0 | – |
| Apple M6 Mac CPU | 128x128, 8-bit | Multimodal.cpp<br>stable-⁠diffusion.cpp | **24.9 s**<br>40.5 s | **12.3 GiB**<br>12.8 GiB | – | – |
| Apple M6 Mac CPU | 128x128, 4-bit | Multimodal.cpp<br>stable-⁠diffusion.cpp | 120 s<br>**67.8 s** | 10.0 GiB<br>9.87 GiB | – | – |
| Apple M6 Mac GPU | 128x128, 8-bit | Multimodal.cpp<br>stable-⁠diffusion.cpp | **5.63 s**<br>7.03 s | **12.2 GiB**<br>13.5 GiB | **7**<br>1 | 24.0 s<br>**22.1 s** |
| Apple M6 Mac GPU | 128x128, 4-bit | Multimodal.cpp<br>stable-⁠diffusion.cpp | 4.42 s<br>**2.69 s** | **9.78 GiB**<br>11.4 GiB | 7<br>**10** | **15.5 s**<br>16.6 s |
