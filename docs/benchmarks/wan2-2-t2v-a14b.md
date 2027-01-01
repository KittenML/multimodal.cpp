# Wan2.2 T2V A14B benchmarks

[All benchmarks](../benchmarks.md) · [How we measured](../benchmarks.md#how-we-measured) · [Run this model](../models/wan22-a14b.md)

![Results of Wan2.2 T2V A14B on each device, for every engine](wan2-2-t2v-a14b.png)

## All results

| Device | Setup | Engine | Time to finish | Peak memory | Real-time users | Cold start |
|---|---|---|---|---|---|---|
| NVIDIA RTX 4090 | 832x480, 81 frames, 10 steps, mixed | Multimodal.cpp<br>stable-⁠diffusion.cpp | 318 s<br>**227 s** | 23.2 GiB<br>**23.0 GiB** | 0<br>0 | 330 s<br>**267 s** |
| NVIDIA RTX 4090 | 832x480, 81 frames, 10 steps, 16-bit | Multimodal.cpp<br>stable-⁠diffusion.cpp | 306 s<br>**228 s** | 23.2 GiB<br>**23.0 GiB** | 0<br>0 | 323 s<br>**248 s** |
| NVIDIA RTX 4090 | 832x480, 81 frames, 10 steps, BF16 | Multimodal.cpp<br>stable-⁠diffusion.cpp<br>PyTorch | 323 s<br>**258 s**<br>312 s | 23.5 GiB<br>23.3 GiB<br>**22.8 GiB** | 0<br>0<br>0 | 312 s<br>**280 s**<br>760 s |
| NVIDIA RTX 4090 | 832x480, 81 frames, 10 steps, 8-bit | Multimodal.cpp<br>stable-⁠diffusion.cpp | 275 s<br>**244 s** | **19.9 GiB**<br>20.7 GiB | 0<br>0 | 278 s<br>**270 s** |
| EPYC 7542 CPU | 416x240, 17 frames, 10 steps, mixed | Multimodal.cpp<br>stable-⁠diffusion.cpp | **1912 s**<br>3500 s | **60.0 GiB**<br>64.1 GiB | 0<br>0 | **1944 s**<br>3500 s |
