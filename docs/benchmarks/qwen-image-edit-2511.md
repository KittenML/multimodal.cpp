# Qwen Image Edit 2511 benchmarks

[All benchmarks](../benchmarks.md) · [How we measured](../benchmarks.md#how-we-measured) · [Run this model](../models/qwen-image-edit.md)

![Results of Qwen Image Edit 2511 on each device, for every engine](qwen-image-edit-2511.png)

## All results

| Device | Setup | Engine | Time to finish | Peak memory | Real-time users | Cold start |
|---|---|---|---|---|---|---|
| NVIDIA A100 80 GB | 1024x1024 editing, 16-bit | Multimodal.cpp<br>stable-⁠diffusion.cpp<br>PyTorch | 120 s<br>139 s<br>**95.2 s** | **42.7 GiB**<br>56.5 GiB<br>66.2 GiB | 0<br>0<br>0 | **156 s**<br>182 s<br>184 s |
| NVIDIA A100 80 GB | 1248x832 editing of 2 pictures, 16-bit | Multimodal.cpp<br>stable-⁠diffusion.cpp<br>PyTorch | 199 s<br>221 s<br>**156 s** | **42.7 GiB**<br>56.5 GiB<br>66.2 GiB | 0<br>0<br>0 | – |
| NVIDIA A100 80 GB | 1024x1024 editing, 8-bit | Multimodal.cpp<br>stable-⁠diffusion.cpp | **127 s**<br>207 s | **24.3 GiB**<br>32.1 GiB | 0<br>0 | **147 s**<br>231 s |
| NVIDIA A100 80 GB | 1248x832 editing of 2 pictures, 8-bit | Multimodal.cpp<br>stable-⁠diffusion.cpp | **217 s**<br>329 s | **24.3 GiB**<br>32.1 GiB | 0<br>0 | – |
| NVIDIA A100 80 GB | 1024x1024 editing, 4-bit | Multimodal.cpp<br>stable-⁠diffusion.cpp | **127 s**<br>210 s | **15.8 GiB**<br>22.3 GiB | 0<br>0 | **204 s**<br>226 s |
| NVIDIA A100 80 GB | 1248x832 editing of 2 pictures, 4-bit | Multimodal.cpp<br>stable-⁠diffusion.cpp | **209 s**<br>333 s | **15.8 GiB**<br>22.3 GiB | 0<br>0 | – |
