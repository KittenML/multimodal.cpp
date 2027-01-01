# Wan2.2 T2V A14B benchmarks

[All benchmarks](../benchmarks.md) · [How we measured](../benchmarks.md#how-we-measured) · [Run this model](../models/wan22-a14b.md)

![Results of Wan2.2 T2V A14B on each device, for every engine](wan2-2-t2v-a14b.png)

## All results

| Device | Setup | Engine | Time to finish | RTF | Peak memory | Real-time users | Cold start |
|---|---|---|---|---|---|---|---|
| NVIDIA RTX 4090 | 832x480, 81 frames, 10 steps, mixed | Multimodal.cpp<br>stable-⁠diffusion.cpp | 318 s<br>**227 s** | 62.9<br>44.9 | 23.2 GiB<br>**23.0 GiB** | 0<br>0 | 330 s<br>**267 s** |
| NVIDIA RTX 4090 | 832x480, 81 frames, 10 steps, 16-bit | Multimodal.cpp<br>stable-⁠diffusion.cpp | 306 s<br>**228 s** | 60.6<br>45 | 23.2 GiB<br>**23.0 GiB** | 0<br>0 | 323 s<br>**248 s** |
| NVIDIA RTX 4090 | 832x480, 81 frames, 10 steps, BF16 | Multimodal.cpp<br>stable-⁠diffusion.cpp<br>PyTorch | 323 s<br>**258 s**<br>312 s | 63.9<br>50.9<br>61.7 | 23.5 GiB<br>23.3 GiB<br>**22.8 GiB** | 0<br>0<br>0 | 312 s<br>**280 s**<br>760 s |
| NVIDIA RTX 4090 | 832x480, 81 frames, 10 steps, 8-bit | Multimodal.cpp<br>stable-⁠diffusion.cpp | 275 s<br>**244 s** | 54.4<br>48.2 | **19.9 GiB**<br>20.7 GiB | 0<br>0 | 278 s<br>**270 s** |
| AMD Radeon RX 7900 XTX | 832x480, 81 frames, 10 steps, Q8_0, first request | Multimodal.cpp<br>stable-⁠diffusion.cpp | **617 s**<br>1893 s | 122<br>374 | **19.6 GiB**<br>20.5 GiB | 0<br>0 | **618 s**<br>1893 s |
| Apple M1 (16 GiB, Metal) | 832x480, 17 frames, 10 steps, Q8_0, first request | Multimodal.cpp | 3473 s | 3,268 | 13.6 GiB | 0 | – |

The Radeon runs used ROCm under WSL2 and different samplers (UniPC and Euler). Both clips showed a walking cat with different framing and motion.
The M1 row reports 13.59 GiB peak resident memory and 4.65 GiB peak footprint.

The GPU rows use builds from before the portable seeded noise change. The Radeon Multimodal.cpp row uses `a68c17066` and the M1 row uses `a301dcef4`.

The portable-seed build `ce08b00fc` served a 512x288, five-frame, ten-step Q8_0 clip on Linux x86-64 CPU in 1,577.815 s (RTF 5,049.01, peak runner RSS 36.57 GiB). The clip shows a coherent orange cat with little pose change and softening in later frames.
