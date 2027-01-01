# Wan2.2 TI2V-5B benchmarks

[All benchmarks](../benchmarks.md) · [How we measured](../benchmarks.md#how-we-measured) · [Run this model](../models/wan.md)

![Results of Wan2.2 TI2V-5B on each device, for every engine](wan2-2-ti2v-5b.png)

## All results

| Device | Setup | Engine | Time to finish | RTF | Peak memory | Real-time users | Cold start |
|---|---|---|---|---|---|---|---|
| Xeon E5-2673 v3 CPU | tiny test clip, 16-bit | Multimodal.cpp<br>PyTorch | **52.2 s**<br>257 s | –<br>– | **15.0 GiB**<br>28.8 GiB | 0<br>0 | – |
| Xeon E5-2673 v3 CPU | tiny test clip, repeat request, 16-bit | Multimodal.cpp<br>stable-⁠diffusion.cpp | 42.6 s<br>**25.8 s** | –<br>– | **15.4 GiB**<br>23.2 GiB | 0<br>0 | – |
| NVIDIA RTX 4090 | 768x448, 49 frames, 16-bit | Multimodal.cpp<br>stable-⁠diffusion.cpp<br>PyTorch | **18.6 s**<br>26.1 s<br>26.9 s | –<br>–<br>– | **16.0 GiB**<br>23.2 GiB<br>19.2 GiB | 0<br>0<br>0 | **32.8 s**<br>42.9 s<br>71.1 s |
| NVIDIA RTX 4090 | 768x448, 49 frames, mixed | Multimodal.cpp<br>stable-⁠diffusion.cpp | **13.7 s**<br>22.9 s | –<br>– | **20.5 GiB**<br>23.4 GiB | 0<br>0 | **18.8 s**<br>32.1 s |
| NVIDIA RTX 5090 | 768x448, 49 frames, 16-bit | Multimodal.cpp<br>stable-⁠diffusion.cpp | **14.2 s**<br>20.3 s | –<br>– | **16.1 GiB**<br>30.5 GiB | 0<br>0 | **26.5 s**<br>33.4 s |
| NVIDIA RTX 5090 | 768x448, 49 frames, mixed | Multimodal.cpp<br>stable-⁠diffusion.cpp | **10.9 s**<br>17.8 s | –<br>– | **20.7 GiB**<br>25.5 GiB | 0<br>0 | **17.7 s**<br>26.8 s |
| AMD Radeon RX 7900 XTX | 768x448, 49 frames, 16-bit | Multimodal.cpp<br>PyTorch | **41.9 s**<br>57.6 s | –<br>– | **16.3 GiB**<br>19.4 GiB | 0<br>0 | **52.7 s**<br>82.0 s |
| AMD Radeon RX 7900 XTX | 768x448, 49 frames, mixed | Multimodal.cpp<br>stable-⁠diffusion.cpp | **29.1 s**<br>69.2 s | –<br>– | **20.8 GiB**<br>23.7 GiB | 0<br>0 | **45.6 s**<br>113 s |
| AMD Instinct MI350X | 512x320, 9 frames, 16-bit | Multimodal.cpp<br>PyTorch | 1.62 s<br>**1.48 s** | –<br>– | 27.0 GiB<br>26.8 GiB | 0<br>0 | – |
| Galaxy S25 | tiny test clip, 4-bit | Multimodal.cpp<br>stable-⁠diffusion.cpp | **47.6 s**<br>152 s | –<br>– | **3.20 GiB**<br>6.86 GiB | 0<br>0 | – |
| iPhone 17 Pro | tiny test clip, 4-bit | Multimodal.cpp<br>stable-⁠diffusion.cpp | **104 s**<br>549 s | –<br>– | – | – | – |
| Apple M6 Mac CPU | 512x320, 9 frames, 8-bit | Multimodal.cpp<br>stable-⁠diffusion.cpp | **139 s**<br>248 s | –<br>– | – | – | – |
| Apple M6 Mac CPU | 512x320, 9 frames, 4-bit | Multimodal.cpp<br>stable-⁠diffusion.cpp | **194 s**<br>285 s | –<br>– | – | – | – |
| Apple M6 Mac GPU | 512x320, 9 frames, 8-bit | Multimodal.cpp<br>stable-⁠diffusion.cpp | **34.9 s**<br>125 s | –<br>– | **5.96 GiB**<br>13.7 GiB | 0<br>0 | **37.8 s**<br>125 s |
| Apple M6 Mac GPU | 512x320, 9 frames, 4-bit | Multimodal.cpp<br>stable-⁠diffusion.cpp | **23.0 s**<br>114 s | –<br>– | **7.78 GiB**<br>10.5 GiB | 0<br>0 | **31.6 s**<br>117 s |
