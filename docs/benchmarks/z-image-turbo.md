# Z-Image Turbo benchmarks

[All benchmarks](../benchmarks.md) · [How we measured](../benchmarks.md#how-we-measured) · [Run this model](../models/z-image.md)

![Results of Z-Image Turbo on each device, for every engine](z-image-turbo.png)

## All results

| Device | Setup | Engine | Time to finish | Peak memory | Real-time users | Cold start |
|---|---|---|---|---|---|---|
| EPYC 9V74 CPU, 8 cores | 256x256, 32-bit | Multimodal.cpp<br>stable-⁠diffusion.cpp<br>PyTorch | **41.7 s**<br>56.9 s<br>58.1 s | – | 0<br>0<br>0 | – |
| EPYC 9V74 CPU, 8 cores | 256x256, 16-bit | Multimodal.cpp<br>stable-⁠diffusion.cpp<br>PyTorch | **21.6 s**<br>38.5 s<br>24.8 s | 19.2 GiB<br>19.2 GiB<br>19.1 GiB | 1<br>0<br>1 | **60.1 s**<br>78.5 s<br>89.4 s |
| EPYC 9V74 CPU, 8 cores | 256x256, 8-bit | Multimodal.cpp<br>stable-⁠diffusion.cpp<br>PyTorch | **23.5 s**<br>39.7 s<br>34.3 s | – | –<br>0<br>0 | – |
| EPYC 9V74 CPU, 8 cores | 256x256, 4-bit | Multimodal.cpp<br>stable-⁠diffusion.cpp<br>PyTorch | **18.0 s**<br>19.4 s<br>53.1 s | – | –<br>–<br>0 | – |
| NVIDIA RTX 4090 | 512x512, 16-bit | Multimodal.cpp<br>stable-⁠diffusion.cpp<br>PyTorch | **830 ms**<br>1.51 s<br>987 ms | – | – | – |
| NVIDIA RTX 4090 | 1024x1024, 16-bit | Multimodal.cpp<br>stable-⁠diffusion.cpp<br>PyTorch | **3.20 s**<br>4.77 s<br>3.89 s | **20.7 GiB**<br>22.6 GiB<br>23.2 GiB | **9**<br>6<br>7 | **15.9 s**<br>17.7 s<br>48.8 s |
| NVIDIA RTX 4090 | 512x512, 8-bit | Multimodal.cpp<br>stable-⁠diffusion.cpp<br>PyTorch | **847 ms**<br>1.21 s<br>1.12 s | – | – | – |
| NVIDIA RTX 4090 | 1024x1024, 8-bit | Multimodal.cpp<br>stable-⁠diffusion.cpp<br>PyTorch | **3.55 s**<br>3.87 s<br>4.05 s | **15.3 GiB**<br>17.2 GiB<br>19.1 GiB | **8**<br>7<br>7 | 13.6 s<br>13.8 s<br>66.8 s |
| NVIDIA RTX 4090 | 512x512, 4-bit | Multimodal.cpp<br>stable-⁠diffusion.cpp<br>PyTorch | **883 ms**<br>1.26 s<br>1.16 s | – | – | – |
| NVIDIA RTX 4090 | 1024x1024, 4-bit | Multimodal.cpp<br>stable-⁠diffusion.cpp<br>PyTorch | **3.68 s**<br>4.05 s<br>4.06 s | **12.4 GiB**<br>14.3 GiB<br>16.3 GiB | **8**<br>7<br>7 | **12.1 s**<br>12.8 s<br>48.2 s |
| AMD Radeon RX 7900 XTX | 512x512, 16-bit | Multimodal.cpp<br>stable-⁠diffusion.cpp<br>PyTorch | 1.99 s<br>4.28 s<br>2.02 s | – | – | – |
| AMD Radeon RX 7900 XTX | 1024x1024, 16-bit | Multimodal.cpp<br>stable-⁠diffusion.cpp<br>PyTorch | **7.79 s**<br>14.5 s<br>26.8 s | 22.9 GiB<br>23.1 GiB<br>**13.4 GiB** | **3**<br>2<br>1 | **14.2 s**<br>22.6 s<br>62.5 s |
| AMD Radeon RX 7900 XTX | 512x512, 8-bit | Multimodal.cpp<br>stable-⁠diffusion.cpp<br>PyTorch | **2.11 s**<br>2.40 s<br>2.19 s | – | – | – |
| AMD Radeon RX 7900 XTX | 1024x1024, 8-bit | Multimodal.cpp<br>stable-⁠diffusion.cpp<br>PyTorch | **8.34 s**<br>10.3 s<br>8.69 s | **14.4 GiB**<br>17.5 GiB<br>21.7 GiB | – | **11.7 s**<br>13.8 s<br>29.1 s |
| AMD Radeon RX 7900 XTX | 512x512, 4-bit | Multimodal.cpp<br>stable-⁠diffusion.cpp<br>PyTorch | **2.14 s**<br>2.48 s<br>2.30 s | – | – | – |
| AMD Radeon RX 7900 XTX | 1024x1024, 4-bit | Multimodal.cpp<br>stable-⁠diffusion.cpp<br>PyTorch | **7.96 s**<br>10.1 s<br>8.21 s | 14.8 GiB<br>14.8 GiB<br>18.4 GiB | – | **12.3 s**<br>17.1 s<br>44.6 s |
| Galaxy S25 | 512x512, 4-bit | Multimodal.cpp<br>stable-⁠diffusion.cpp | **729 s**<br>758 s | **5.97 GiB**<br>7.01 GiB | 0<br>0 | **729 s**<br>758 s |
| Apple M6 Mac CPU | 256x256, 8-bit | Multimodal.cpp<br>stable-⁠diffusion.cpp<br>PyTorch | 50.9 s<br>58.9 s<br>**45.6 s** | 13.1 GiB<br>12.1 GiB<br>11.9 GiB | 0<br>0<br>0 | 71.3 s<br>57.4 s<br>**52.1 s** |
| Apple M6 Mac GPU | 512x512, 8-bit | Multimodal.cpp<br>stable-⁠diffusion.cpp<br>PyTorch | **25.6 s**<br>29.2 s<br>34.3 s | 12.0 GiB<br>**11.6 GiB**<br>12.6 GiB | 1<br>1<br>0 | 36.3 s<br>**28.2 s**<br>41.8 s |
