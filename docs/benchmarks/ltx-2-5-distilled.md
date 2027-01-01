# LTX-2.5 distilled benchmarks

[All benchmarks](../benchmarks.md) · [How we measured](../benchmarks.md#how-we-measured) · [Run this model](../models/ltx.md)

![Results of LTX-2.5 distilled on each device](ltx-2-5-distilled.png)

## All results

| Device | Setup | Engine | Time to finish | RTF | Peak memory | Real-time users | Cold start |
|---|---|---|---|---|---|---|---|
| Ryzen 9 9950X CPU | 768x448, 49 frames, 16-bit | Multimodal.cpp | 453 s | – | 29.9 GiB | 0 | 447 s |
| Ryzen 9 9950X CPU | 768x448, 49 frames, 8-bit | Multimodal.cpp<br>stable-⁠diffusion.cpp | **290 s**<br>531 s | –<br>– | **26.3 GiB**<br>29.9 GiB | 0<br>0 | **292 s**<br>520 s |
| NVIDIA RTX 6000 Ada | 768x448, 49 frames, 16-bit | Multimodal.cpp<br>stable-⁠diffusion.cpp<br>PyTorch | **7.61 s**<br>11.2 s<br>13.9 s | –<br>–<br>– | 37.6 GiB<br>46.8 GiB<br>36.9 GiB | 0<br>0<br>0 | **15.0 s**<br>28.0 s<br>71.2 s |
| NVIDIA RTX 6000 Ada | 768x448, 49 frames, 8-bit | Multimodal.cpp<br>stable-⁠diffusion.cpp | **3.35 s**<br>7.31 s | –<br>– | **37.1 GiB**<br>41.3 GiB | 0<br>0 | **10.5 s**<br>16.6 s |
| AMD Radeon RX 7900 XTX | 768x448, 49 frames, 16-bit | Multimodal.cpp<br>stable-⁠diffusion.cpp | **156 s**<br>252 s | –<br>– | **22.9 GiB**<br>23.8 GiB | 0<br>0 | 172 s<br>174 s |
| AMD Radeon RX 7900 XTX | 768x448, 49 frames, 8-bit | Multimodal.cpp<br>stable-⁠diffusion.cpp | **38.8 s**<br>76.1 s | –<br>– | 23.4 GiB<br>23.4 GiB | 0<br>0 | **50.0 s**<br>65.5 s |
