# Wan2.1 T2V 1.3B benchmarks

[All benchmarks](../benchmarks.md) · [How we measured](../benchmarks.md#how-we-measured) · [Run this model](../models/wan21.md)

![Results of Wan2.1 T2V 1.3B on each device, for every engine](wan2-1-t2v-1-3b.png)

“16-bit” denotes BF16 weights. Radeon peaks are measured above idle. Radeon walking fidelity remains unverified at 10 steps. Both RX 9070 XT engines showed walking at 50 steps.

## All results

| Device | Setup | Engine | Time to finish | Peak memory | Real-time users | Cold start |
|---|---|---|---|---|---|---|
| NVIDIA RTX 4090 | 832x480, 81 frames, 50 steps, mixed | Multimodal.cpp<br>stable-⁠diffusion.cpp | **229 s**<br>254 s | **14.8 GiB**<br>22.4 GiB | 0<br>0 | **232 s**<br>258 s |
| NVIDIA RTX 4090 | 832x480, 81 frames, 50 steps, 16-bit | Multimodal.cpp<br>stable-⁠diffusion.cpp<br>PyTorch | **239 s**<br>259 s<br>261 s | 18.8 GiB<br>22.4 GiB<br>**13.5 GiB** | 0<br>0<br>0 | **242 s**<br>266 s<br>269 s |
| NVIDIA RTX 4090 | 832x480, 81 frames, 50 steps, FP16 | Multimodal.cpp<br>stable-⁠diffusion.cpp<br>PyTorch | **229 s**<br>253 s<br>273 s | 18.9 GiB<br>22.5 GiB<br>**13.5 GiB** | 0<br>0<br>0 | **231 s**<br>260 s<br>273 s |
| NVIDIA RTX 4090 | 832x480, 81 frames, 50 steps, 32-bit | Multimodal.cpp<br>stable-⁠diffusion.cpp<br>PyTorch | 1347 s<br>1676 s<br>**1180 s** | **17.8 GiB**<br>23.4 GiB<br>22.0 GiB | 0<br>0<br>0 | 1341 s<br>1698 s<br>**1182 s** |
| NVIDIA RTX 4090 | 832x480, 81 frames, 50 steps, 8-bit | Multimodal.cpp<br>stable-⁠diffusion.cpp | 262 s<br>**248 s** | **13.6 GiB**<br>21.1 GiB | 0<br>0 | 266 s<br>**251 s** |
| NVIDIA RTX 4090 | 832x480, 81 frames, 50 steps, 4-bit | Multimodal.cpp<br>stable-⁠diffusion.cpp | 264 s<br>**247 s** | **10.8 GiB**<br>18.1 GiB | 0<br>0 | 269 s<br>**250 s** |
| AMD Radeon RX 9070 XT | 832x480, 81 frames, 50 steps, mixed, peer VAE tiling | Multimodal.cpp<br>stable-⁠diffusion.cpp | 811 s<br>767 s | 8.69 GiB<br>11.3 GiB | 0<br>0 | 2326 s<br>2385 s |
| AMD Radeon RX 9070 XT | 832x480, 81 frames, 10 steps, mixed, peer VAE tiling | Multimodal.cpp<br>stable-⁠diffusion.cpp | NOT RUN<br>217 s | 8.20 GiB<br>11.3 GiB | NOT RUN<br>0 | 286 s<br>566 s |
| NVIDIA RTX 3060 12 GB | 832x480, 81 frames, 10 steps, mixed | Multimodal.cpp<br>stable-⁠diffusion.cpp | **300 s**<br>334 s | **7.30 GiB**<br>11.1 GiB | 0<br>0 | **308 s**<br>338 s |
| NVIDIA RTX 3060 12 GB | 832x480, 81 frames, 10 steps, 16-bit | Multimodal.cpp<br>stable-⁠diffusion.cpp<br>PyTorch | **302 s**<br>354 s<br>308 s | **9.40 GiB**<br>11.1 GiB<br>11.3 GiB | 0<br>0<br>0 | **303 s**<br>359 s<br>318 s |
| NVIDIA RTX 3060 12 GB | 832x480, 81 frames, 10 steps, FP16 | Multimodal.cpp<br>stable-⁠diffusion.cpp<br>PyTorch | **292 s**<br>335 s<br>402 s | 9.40 GiB<br>11.1 GiB<br>**9.10 GiB** | 0<br>0<br>0 | **294 s**<br>340 s<br>411 s |
| NVIDIA RTX 3060 12 GB | 832x480, 81 frames, 10 steps, 32-bit | Multimodal.cpp<br>stable-⁠diffusion.cpp<br>PyTorch | NOT RUN<br>**410 s**<br>1497 s | NOT RUN<br>11.2 GiB<br>**9.07 GiB** | NOT RUN<br>0<br>0 | NOT RUN<br>**422 s**<br>1498 s |
| NVIDIA RTX 3060 12 GB | 832x480, 81 frames, 10 steps, 8-bit | Multimodal.cpp<br>stable-⁠diffusion.cpp | **298 s**<br>331 s | **7.30 GiB**<br>11.0 GiB | 0<br>0 | **300 s**<br>335 s |
| NVIDIA RTX 3060 12 GB | 832x480, 81 frames, 10 steps, 4-bit | Multimodal.cpp<br>stable-⁠diffusion.cpp | **300 s**<br>332 s | **10.5 GiB**<br>11.0 GiB | 0<br>0 | **302 s**<br>335 s |
| AMD Radeon RX 7900 XTX | 832x480, 81 frames, 10 steps, mixed, peer CPU offload | Multimodal.cpp<br>stable-⁠diffusion.cpp | **112 s**<br>337 s | 15.4 GiB<br>**14.9 GiB** | 0<br>0 | **117 s**<br>343 s |
| AMD Radeon RX 7900 XTX | 832x480, 81 frames, 10 steps, mixed, resident weights | Multimodal.cpp<br>stable-⁠diffusion.cpp | 109 s<br>331 s | 15.4 GiB<br>22.6 GiB | 0<br>0 | 115 s<br>353 s |
| AMD Radeon RX 7900 XTX | 832x480, 81 frames, 10 steps, 16-bit | Multimodal.cpp<br>stable-⁠diffusion.cpp<br>PyTorch | **112 s**<br>339 s<br>991 s | 19.5 GiB<br>**14.9 GiB**<br>20.4 GiB | 0<br>0<br>0 | **119 s**<br>346 s<br>1302 s |
| AMD Radeon RX 7900 XTX | 832x480, 81 frames, 10 steps, FP16 | Multimodal.cpp<br>stable-⁠diffusion.cpp<br>PyTorch | **115 s**<br>338 s<br>1003 s | 19.5 GiB<br>**14.9 GiB**<br>20.3 GiB | 0<br>0<br>0 | **124 s**<br>366 s<br>1040 s |
| AMD Radeon RX 7900 XTX | 832x480, 81 frames, 10 steps, 32-bit | Multimodal.cpp<br>stable-⁠diffusion.cpp<br>PyTorch | **427 s**<br>489 s<br>2154 s | **18.8 GiB**<br>21.5 GiB<br>22.2 GiB | 0<br>0<br>0 | **427 s**<br>569 s<br>2260 s |
| AMD Radeon RX 7900 XTX | 832x480, 81 frames, 10 steps, 8-bit | Multimodal.cpp<br>stable-⁠diffusion.cpp | **117 s**<br>340 s | **14.0 GiB**<br>14.5 GiB | 0<br>0 | **122 s**<br>346 s |
| AMD Radeon RX 7900 XTX | 832x480, 81 frames, 10 steps, 4-bit | Multimodal.cpp<br>stable-⁠diffusion.cpp | **118 s**<br>346 s | **11.3 GiB**<br>14.6 GiB | 0<br>0 | **121 s**<br>345 s |
| Apple M6 Mac GPU | 832x480, 33 frames, 50 steps, mixed | Multimodal.cpp | 1993 s | 4.67 GiB | – | – |
