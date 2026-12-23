# Wan2.2 TI2V-5B benchmarks

[All benchmarks](../benchmarks.md) · [How we measured](../benchmarks.md#how-we-measured) · [Run this model](../models/wan.md)

![Results of Wan2.2 TI2V-5B on each device, for every engine](wan2-2-ti2v-5b.png)

## All results

| Device | Setup | Engine | Time to finish | Peak memory | Real-time users | Cold start |
|---|---|---|---|---|---|---|
| NVIDIA RTX 4090 | 768x448, 49 frames, 16-bit | Multimodal.cpp<br>stable-⁠diffusion.cpp<br>PyTorch | **18.6 s**<br>26.1 s<br>26.9 s | **16.0 GiB**<br>23.2 GiB<br>19.2 GiB | 0<br>0<br>0 | **32.8 s**<br>42.9 s<br>71.1 s |
| NVIDIA RTX 4090 | 768x448, 49 frames, mixed | Multimodal.cpp<br>stable-⁠diffusion.cpp | **13.7 s**<br>22.9 s | **20.5 GiB**<br>23.4 GiB | 0<br>0 | **18.8 s**<br>32.1 s |
| NVIDIA RTX 5090 | 768x448, 49 frames, 16-bit | Multimodal.cpp<br>stable-⁠diffusion.cpp | **14.2 s**<br>20.3 s | **16.1 GiB**<br>30.5 GiB | 0<br>0 | **26.5 s**<br>33.4 s |
| NVIDIA RTX 5090 | 768x448, 49 frames, mixed | Multimodal.cpp<br>stable-⁠diffusion.cpp | **10.9 s**<br>17.8 s | **20.7 GiB**<br>25.5 GiB | 0<br>0 | **17.7 s**<br>26.8 s |
| AMD Radeon RX 7900 XTX | 768x448, 49 frames, 16-bit | Multimodal.cpp<br>PyTorch | **41.9 s**<br>57.6 s | **16.3 GiB**<br>19.4 GiB | 0<br>0 | **52.7 s**<br>82.0 s |
| AMD Radeon RX 7900 XTX | 768x448, 49 frames, mixed | Multimodal.cpp<br>stable-⁠diffusion.cpp | **29.1 s**<br>69.2 s | **20.8 GiB**<br>23.7 GiB | 0<br>0 | **45.6 s**<br>113 s |
| AMD Instinct MI350X | 512x320, 9 frames, 16-bit | Multimodal.cpp<br>PyTorch | 1.62 s<br>**1.48 s** | 27.0 GiB<br>26.8 GiB | 0<br>0 | – |
