# FLUX.2 Klein benchmarks

[All benchmarks](../benchmarks.md) · [How we measured](../benchmarks.md#how-we-measured) · [Run this model](../models/flux2.md)

![Results of FLUX.2 Klein on each device, for every engine](flux-2-klein.png)

## All results

| Device | Setup | Engine | Time to finish | Peak memory | Real-time users | Cold start |
|---|---|---|---|---|---|---|
| R9 7945HX CPU, 8 cores | 256x256, 16-bit | Multimodal.cpp<br>stable-⁠diffusion.cpp<br>PyTorch | 14.0 s<br>40.7 s<br>**13.2 s** | **12.8 GiB**<br>15.8 GiB<br>15.8 GiB | 2<br>0<br>2 | **16.9 s**<br>42.5 s<br>22.8 s |
| R9 7945HX CPU, 8 cores | 256x256 editing, 16-bit | Multimodal.cpp<br>stable-⁠diffusion.cpp<br>PyTorch | 18.5 s<br>48.3 s<br>**17.3 s** | **12.8 GiB**<br>15.8 GiB<br>15.8 GiB | – | – |
| NVIDIA L4 | 512x512, 16-bit | Multimodal.cpp<br>stable-⁠diffusion.cpp<br>PyTorch | **893 ms**<br>1.58 s<br>1.00 s | **14.3 GiB**<br>16.7 GiB<br>19.5 GiB | – | – |
| NVIDIA L4 | 1024x1024, 16-bit | Multimodal.cpp<br>stable-⁠diffusion.cpp<br>PyTorch | **3.01 s**<br>4.82 s<br>3.23 s | **14.3 GiB**<br>16.7 GiB<br>19.5 GiB | 9<br>6<br>9 | **6.2 s**<br>8.2 s<br>18.9 s |
| NVIDIA L4 | 1024x1024 editing, 16-bit | Multimodal.cpp<br>stable-⁠diffusion.cpp<br>PyTorch | **6.25 s**<br>9.20 s<br>6.55 s | **14.3 GiB**<br>16.7 GiB<br>19.5 GiB | – | – |
| AMD Radeon RX 7900 XTX | 512x512, 16-bit | Multimodal.cpp<br>stable-⁠diffusion.cpp<br>PyTorch | **849 ms**<br>1.18 s<br>900 ms | **16.7 GiB**<br>17.7 GiB<br>– | – | – |
| AMD Radeon RX 7900 XTX | 1024x1024, 16-bit | Multimodal.cpp<br>stable-⁠diffusion.cpp<br>PyTorch | **2.68 s**<br>3.74 s<br>3.37 s | **16.7 GiB**<br>17.7 GiB<br>– | **11**<br>7<br>8 | **7.7 s**<br>8.7 s<br>29.5 s |
| AMD Radeon RX 7900 XTX | 1024x1024 editing, 16-bit | Multimodal.cpp<br>stable-⁠diffusion.cpp<br>PyTorch | **5.26 s**<br>7.18 s<br>– | **16.7 GiB**<br>17.7 GiB<br>– | – | – |
| Galaxy S25 | 512x512, 4-bit | Multimodal.cpp<br>stable-⁠diffusion.cpp | 523 s<br>**467 s** | **4.56 GiB**<br>7.08 GiB | 0<br>0 | 524 s<br>**467 s** |
| Apple M6 Mac CPU | 256x256, 8-bit | Multimodal.cpp<br>stable-⁠diffusion.cpp<br>PyTorch | **23.3 s**<br>109 s<br>35.6 s | 9.75 GiB<br>9.84 GiB<br>12.7 GiB | **1**<br>0<br>0 | **32.3 s**<br>114 s<br>39.6 s |
| Apple M6 Mac GPU | 512x512, 8-bit | Multimodal.cpp<br>stable-⁠diffusion.cpp<br>PyTorch | **5.67 s**<br>5.86 s<br>25.7 s | **9.41 GiB**<br>11.6 GiB<br>13.4 GiB | 1<br>1<br>1 | 12.0 s<br>**11.0 s**<br>30.2 s |
