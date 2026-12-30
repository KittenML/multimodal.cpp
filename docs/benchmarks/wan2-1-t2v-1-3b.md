# Wan2.1 T2V 1.3B benchmarks

[All benchmarks](../benchmarks.md) · [How we measured](../benchmarks.md#how-we-measured) · [Run this model](../models/wan21.md)

![Results of Wan2.1 T2V 1.3B on each device, for every engine](wan2-1-t2v-1-3b.png)

## Incomplete measurements

- RTX 3060 12 GB, Multimodal.cpp FP32 returned `Wan weights do not fit on the device` (`cudaMalloc failed: out of memory`).
- Mac CPU, stable-diffusion.cpp BF16 returned `sd-server job timeout`. The retry measured cold start only.
- Windows CPU, PyTorch FP16 was interrupted by a Windows Update restart. The retry measured cold start only.
- Galaxy S25, the benchmark recorded request latency only.
- RX 9070 XT, the 10-step native warm request returned `a single model ID is required`. The retry reached the 25-minute deadline and returned `runner_unavailable`.
- RX 9070 XT, the 10-step resident peer hit the 25-minute deadline after a device-memory precheck. The measured peer runs use VAE tiling.

The 10-step Radeon diagnostics leave walking fidelity unverified. At 50 steps both RX 9070 XT engines produced samples of a cat walking through grass. The Radeon reruns report peak device memory above idle.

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
| EPYC 7763 CPU | 416x240, 17 frames, 10 steps, mixed | Multimodal.cpp<br>stable-⁠diffusion.cpp | **156 s**<br>232 s | **9.60 GiB**<br>13.4 GiB | 0<br>0 | **171 s**<br>234 s |
| EPYC 7763 CPU | 416x240, 17 frames, 10 steps, 16-bit | Multimodal.cpp<br>stable-⁠diffusion.cpp<br>PyTorch | **181 s**<br>280 s<br>507 s | **13.7 GiB**<br>18.4 GiB<br>32.1 GiB | 0<br>0<br>0 | **181 s**<br>301 s<br>533 s |
| EPYC 7763 CPU | 416x240, 17 frames, 10 steps, FP16 | Multimodal.cpp<br>stable-⁠diffusion.cpp<br>PyTorch | **151 s**<br>239 s<br>451 s | **13.6 GiB**<br>18.4 GiB<br>41.1 GiB | 0<br>0<br>0 | **154 s**<br>244 s<br>475 s |
| EPYC 7763 CPU | 416x240, 17 frames, 10 steps, 32-bit | Multimodal.cpp<br>stable-⁠diffusion.cpp<br>PyTorch | 179 s<br>314 s<br>**134 s** | **25.1 GiB**<br>29.7 GiB<br>25.8 GiB | 0<br>0<br>0 | 179 s<br>336 s<br>**152 s** |
| EPYC 7763 CPU | 416x240, 17 frames, 10 steps, 8-bit | Multimodal.cpp<br>stable-⁠diffusion.cpp | **168 s**<br>210 s | **8.40 GiB**<br>12.2 GiB | 0<br>0 | **169 s**<br>212 s |
| EPYC 7763 CPU | 416x240, 17 frames, 10 steps, 4-bit | Multimodal.cpp<br>stable-⁠diffusion.cpp | **138 s**<br>171 s | **5.60 GiB**<br>9.30 GiB | 0<br>0 | **140 s**<br>181 s |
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
| Apple M6 Mac GPU | 416x240, 17 frames, 10 steps, mixed | Multimodal.cpp<br>stable-⁠diffusion.cpp | **34.0 s**<br>208 s | **4.70 GiB**<br>10.8 GiB | 0<br>0 | **31.2 s**<br>265 s |
| Apple M6 Mac GPU | 416x240, 17 frames, 10 steps, 16-bit | Multimodal.cpp<br>stable-⁠diffusion.cpp | **39.1 s**<br>260 s | **8.80 GiB**<br>15.4 GiB | 0<br>0 | **39.9 s**<br>268 s |
| Apple M6 Mac GPU | 416x240, 17 frames, 10 steps, FP16 | Multimodal.cpp<br>stable-⁠diffusion.cpp | **42.3 s**<br>247 s | **8.80 GiB**<br>15.5 GiB | 0<br>0 | **42.9 s**<br>284 s |
| Apple M6 Mac GPU | 416x240, 17 frames, 10 steps, 8-bit | Multimodal.cpp<br>stable-⁠diffusion.cpp | **31.6 s**<br>195 s | **4.70 GiB**<br>8.90 GiB | 0<br>0 | **29.0 s**<br>249 s |
| Apple M6 Mac GPU | 416x240, 17 frames, 10 steps, 4-bit | Multimodal.cpp<br>stable-⁠diffusion.cpp | **27.8 s**<br>196 s | **4.40 GiB**<br>5.60 GiB | 0<br>0 | **28.4 s**<br>233 s |
| Apple M6 Mac CPU | 416x240, 17 frames, 10 steps, mixed | Multimodal.cpp<br>stable-⁠diffusion.cpp | **304 s**<br>568 s | **9.10 GiB**<br>13.4 GiB | 0<br>0 | **315 s**<br>605 s |
| Apple M6 Mac CPU | 416x240, 17 frames, 10 steps, 16-bit | Multimodal.cpp<br>stable-⁠diffusion.cpp | 319 s<br>NOT RUN | **8.80 GiB**<br>13.6 GiB | 0<br>0 | **321 s**<br>4997 s |
| Apple M6 Mac CPU | 416x240, 17 frames, 10 steps, FP16 | Multimodal.cpp<br>stable-⁠diffusion.cpp | **320 s**<br>625 s | **8.80 GiB**<br>13.6 GiB | 0<br>0 | **323 s**<br>661 s |
| Apple M6 Mac CPU | 416x240, 17 frames, 10 steps, 8-bit | Multimodal.cpp<br>stable-⁠diffusion.cpp | **221 s**<br>290 s | **7.90 GiB**<br>12.2 GiB | 0<br>0 | **228 s**<br>327 s |
| Apple M6 Mac CPU | 416x240, 17 frames, 10 steps, 4-bit | Multimodal.cpp<br>stable-⁠diffusion.cpp | **267 s**<br>330 s | **5.10 GiB**<br>9.20 GiB | 0<br>0 | **274 s**<br>413 s |
| EPYC 9V45 Windows CPU | 416x240, 17 frames, 10 steps, mixed | Multimodal.cpp<br>stable-⁠diffusion.cpp | **628 s**<br>758 s | 14.9 GiB<br>**8.60 GiB** | 0<br>0 | **608 s**<br>727 s |
| EPYC 9V45 Windows CPU | 416x240, 17 frames, 10 steps, 16-bit | Multimodal.cpp<br>stable-⁠diffusion.cpp<br>PyTorch | 437 s<br>552 s<br>**311 s** | 23.0 GiB<br>**13.6 GiB**<br>19.3 GiB | 0<br>0<br>0 | 454 s<br>592 s<br>**406 s** |
| EPYC 9V45 Windows CPU | 416x240, 17 frames, 10 steps, FP16 | Multimodal.cpp<br>stable-⁠diffusion.cpp<br>PyTorch | **643 s**<br>756 s<br>NOT RUN | 23.0 GiB<br>**13.6 GiB**<br>26.9 GiB | 0<br>0<br>0 | **655 s**<br>799 s<br>3296 s |
| EPYC 9V45 Windows CPU | 416x240, 17 frames, 10 steps, 32-bit | Multimodal.cpp<br>stable-⁠diffusion.cpp<br>PyTorch | **508 s**<br>904 s<br>656 s | 25.3 GiB<br>**22.8 GiB**<br>25.7 GiB | 0<br>0<br>0 | **486 s**<br>1584 s<br>818 s |
| EPYC 9V45 Windows CPU | 416x240, 17 frames, 10 steps, 8-bit | Multimodal.cpp<br>stable-⁠diffusion.cpp | **512 s**<br>750 s | 12.5 GiB<br>**7.40 GiB** | 0<br>0 | **522 s**<br>784 s |
| EPYC 9V45 Windows CPU | 416x240, 17 frames, 10 steps, 4-bit | Multimodal.cpp<br>stable-⁠diffusion.cpp | 282 s<br>**254 s** | 6.90 GiB<br>**6.40 GiB** | 0<br>0 | 271 s<br>**263 s** |
| Galaxy S25 | 416x240, 17 frames, 10 steps, 4-bit | Multimodal.cpp | 1048 s | NOT RUN | 0 | NOT RUN |
