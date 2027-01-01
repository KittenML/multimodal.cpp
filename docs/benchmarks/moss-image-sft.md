# MOSS-Image SFT benchmarks

[All benchmarks](../benchmarks.md) · [How we measured](../benchmarks.md#how-we-measured) · [Run this model](../models/moss-image.md)

![MOSS-Image SFT time and peak memory by engine on NVIDIA RTX 6000 Ada](moss-image-sft.png)

## All results

Desktop and server rows use 50 steps. The latency is the median for one request. [InferenceKit `6352d43d`](https://github.com/KittenML/inferencekit/commit/6352d43dc5dc3ded6342582dc4bca559d7c1d126) · [stable-diffusion.cpp `400a5305`](https://github.com/leejet/stable-diffusion.cpp/commit/400a53052b71177602590abfb33f8a39829d7d0a)

| Device | Setup | Engine | Time to finish | Peak memory | Cold start |
|---|---|---|---|---|---|
| NVIDIA RTX 6000 Ada | 512x512, `f32` | Multimodal.cpp<br>stable-⁠diffusion.cpp<br>PyTorch (CPU offload) | 19.1 s<br>18.4 s<br>103 s | 33.0 GiB<br>34.6 GiB<br>31.9 GiB | 25.0 s<br>34.7 s<br>168 s |
| NVIDIA RTX 6000 Ada | 1024x1024, `f32` | Multimodal.cpp<br>stable-⁠diffusion.cpp<br>PyTorch (CPU offload) | 80.1 s<br>64.5 s<br>270 s | 35.1 GiB<br>36.4 GiB<br>31.9 GiB | – |
| NVIDIA RTX 6000 Ada | 512x512, `bf16` | Multimodal.cpp<br>stable-⁠diffusion.cpp<br>PyTorch<br>PyTorch (compiled blocks) | 10.0 s<br>12.5 s<br>12.0 s<br>10.4 s | 23.5 GiB<br>25.5 GiB<br>27.4 GiB<br>27.1 GiB | 13.9 s<br>26.7 s<br>37.9 s<br>37.7 s |
| NVIDIA RTX 6000 Ada | 1024x1024, `bf16` | Multimodal.cpp<br>stable-⁠diffusion.cpp<br>PyTorch<br>PyTorch (compiled blocks) | 40.9 s<br>47.5 s<br>51.7 s<br>41.7 s | 25.7 GiB<br>27.4 GiB<br>31.9 GiB<br>31.6 GiB | – |
| NVIDIA RTX 6000 Ada | 512x512, `f16` | Multimodal.cpp<br>stable-⁠diffusion.cpp | 10.5 s<br>11.7 s | 23.5 GiB<br>25.6 GiB | 15.5 s<br>18.9 s |
| NVIDIA RTX 6000 Ada | 1024x1024, `f16` | Multimodal.cpp<br>stable-⁠diffusion.cpp | 43.7 s<br>44.6 s | 25.2 GiB<br>27.4 GiB | – |
| NVIDIA RTX 6000 Ada | 512x512, `q8_0` | Multimodal.cpp<br>stable-⁠diffusion.cpp | 9.50 s<br>10.6 s | 13.1 GiB<br>14.5 GiB | 12.8 s<br>16.3 s |
| NVIDIA RTX 6000 Ada | 1024x1024, `q8_0` | Multimodal.cpp<br>stable-⁠diffusion.cpp | 39.5 s<br>39.4 s | 15.3 GiB<br>16.3 GiB | – |
| NVIDIA RTX 6000 Ada | 512x512, `q4_k` | Multimodal.cpp | 9.45 s | 7.59 GiB | 12.2 s |
| NVIDIA RTX 6000 Ada | 512x512, `q4_k` transformer, `q4_k_m` text encoder | stable-⁠diffusion.cpp | 10.8 s | 8.96 GiB | 14.7 s |
| NVIDIA RTX 6000 Ada | 1024x1024, `q4_k` | Multimodal.cpp | 39.7 s | 9.28 GiB | – |
| NVIDIA RTX 6000 Ada | 1024x1024, `q4_k` transformer, `q4_k_m` text encoder | stable-⁠diffusion.cpp | 39.7 s | 10.7 GiB | – |
| NVIDIA L4, Windows | 512x512, `q4_k` | Multimodal.cpp | 29.8 s | 7.50 GiB | – |
| NVIDIA L4, Windows | 512x512, `q8_0` | Multimodal.cpp | 29.2 s | 13.1 GiB | – |
| AMD RX 7900 XTX | 512x512, `q4_k` | Multimodal.cpp | 24.5 s | 7.60 GiB | 27.5 s |
| AMD RX 7900 XTX | 512x512, `q4_k` transformer, `q4_k_m` text encoder | stable-⁠diffusion.cpp | 20.9 s | 8.73 GiB | 25.9 s |
| AMD RX 7900 XTX | 1024x1024, `q4_k` | Multimodal.cpp | 103 s | 9.60 GiB | – |
| AMD RX 7900 XTX | 1024x1024, `q4_k` transformer, `q4_k_m` text encoder | stable-⁠diffusion.cpp | 94.3 s | 10.7 GiB | – |
| AMD RX 7900 XTX | 512x512, `q8_0` | Multimodal.cpp<br>stable-⁠diffusion.cpp | 23.6 s<br>19.9 s | 13.2 GiB<br>14.0 GiB | 26.9 s<br>25.9 s |
| AMD RX 7900 XTX | 1024x1024, `q8_0` | Multimodal.cpp<br>stable-⁠diffusion.cpp | 99.6 s<br>91.7 s | 15.2 GiB<br>16.3 GiB | – |
| AMD RX 7900 XTX | 512x512, `bf16` | Multimodal.cpp<br>stable-⁠diffusion.cpp (CPU offload)<br>PyTorch (CPU offload)<br>PyTorch (compiled blocks, CPU offload) | 26.3 s<br>22.6 s<br>46.1 s<br>41.8 s | 11.0 GiB<br>15.5 GiB<br>16.2 GiB<br>16.2 GiB | 30.7 s<br>55.1 s<br>109 s<br>86.1 s |
| AMD RX 7900 XTX | 1024x1024, `bf16` | Multimodal.cpp<br>stable-⁠diffusion.cpp (CPU offload)<br>PyTorch (CPU offload) | 93.0 s<br>99.9 s<br>189 s | 13.1 GiB<br>15.9 GiB<br>16.2 GiB | – |
| AMD RX 7900 XTX | 512x512, `f16` | Multimodal.cpp<br>stable-⁠diffusion.cpp (CPU offload)<br>PyTorch (CPU offload)<br>PyTorch (compiled blocks, CPU offload) | 31.3 s<br>26.3 s<br>55.7 s<br>52.8 s | 11.1 GiB<br>15.3 GiB<br>16.2 GiB<br>16.2 GiB | 37.2 s<br>54.2 s<br>71.5 s<br>79.0 s |
| AMD RX 7900 XTX | 1024x1024, `f16` | Multimodal.cpp<br>stable-⁠diffusion.cpp (CPU offload) | 112 s<br>101 s | 13.2 GiB<br>15.9 GiB | – |
| AMD RX 7900 XTX | 512x512, `f32` | Multimodal.cpp<br>stable-⁠diffusion.cpp (CPU offload) | 57.1 s<br>58.7 s | 20.5 GiB<br>19.3 GiB | 64.4 s<br>135 s |
| AMD RX 7900 XTX | 1024x1024, `f32` | Multimodal.cpp<br>stable-⁠diffusion.cpp (CPU offload) | 196 s<br>210 s | 22.5 GiB<br>20.3 GiB | – |
| AMD EPYC 9R14, 16 vCPUs | 256x256, `q4_k` | Multimodal.cpp | 105 s | 6.90 GiB | 107 s |
| AMD EPYC 9R14, 16 vCPUs | 256x256, `q4_k` transformer, `q4_k_m` text encoder | stable-⁠diffusion.cpp | 107 s | 8.21 GiB | 163 s |
| AMD EPYC 9R14, 16 vCPUs | 256x256, `q8_0` | Multimodal.cpp<br>stable-⁠diffusion.cpp | 183 s<br>335 s | 12.4 GiB<br>13.8 GiB | 181 s<br>409 s |
| AMD EPYC 9R14, 16 vCPUs | 256x256, `bf16` | Multimodal.cpp<br>stable-⁠diffusion.cpp<br>PyTorch | 131 s<br>278 s<br>113 s | 23.0 GiB<br>24.9 GiB<br>23.2 GiB | 145 s<br>502 s<br>300 s |
| AMD EPYC 9R14, 16 vCPUs | 256x256, `f16` | Multimodal.cpp<br>stable-⁠diffusion.cpp<br>PyTorch | 194 s<br>396 s<br>725 s | 23.0 GiB<br>24.9 GiB<br>26.0 GiB | 324 s<br>465 s<br>741 s |
| AMD EPYC 9R14, 16 vCPUs | 256x256, `f32` | Multimodal.cpp<br>stable-⁠diffusion.cpp<br>PyTorch | 219 s<br>568 s<br>303 s | 32.3 GiB<br>33.9 GiB<br>55.9 GiB | 366 s<br>706 s<br>331 s |
| Pixel 10 Pro, CPU | 256x256, 10 steps, `q4_k` | Multimodal.cpp | 272 s | 6.73 GiB | – |
| Pixel 10 Pro, CPU | 256x256, 10 steps, `q4_k` transformer, `q4_k_m` text encoder | stable-⁠diffusion.cpp | 287 s | 8.07 GiB | – |
| Pixel 10 Pro, CPU | 256x256, 10 steps, `q8_0` | Multimodal.cpp<br>stable-⁠diffusion.cpp | 534 s<br>336 s | 7.91 GiB RSS, 6.94 GiB swap<br>9.48 GiB | – |
| iPhone 16 Plus, Metal | 256x256, 10 steps, `q4_k` | Multimodal.cpp `068f4089` | 85.8 s warm | 698 MiB footprint | 818 s with weight transfer |
| iPhone 17 Pro Max, Metal | 256x256, 10 steps, `q8_0` | Multimodal.cpp `ed99ef33` | 35.3 s warm | 909 MiB footprint | 1,186 s with weight transfer |

The Windows L4 rows report requested settings and two images per precision after one warmup. The Radeon Q4 runs overlapped staging other precision files. The Pixel timings each cover one first request. Multimodal.cpp loads the model during the request. stable-diffusion.cpp loads it before the request. Pixel memory is peak RSS. Swap is the highest sampled value.

Radeon PyTorch `f32` was NOT RUN in both eager and compiled modes. The host ran out of RAM while loading the encoder and killed the server (exit `-9`).

An earlier iPhone 17 Pro Max build returned no `q4_k` image at 1024x1024 and 50 steps within the 2,500 s InferenceKit limit. See [the iPhone follow-up](https://github.com/KittenML/multimodal.cpp/issues/1269).
