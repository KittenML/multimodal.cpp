# ACE-Step 1.5 benchmarks

[All benchmarks](../benchmarks.md) · [How we measured](../benchmarks.md#how-we-measured) · [Run this model](../models/ace-step.md)

## All results

| Device | Setup | Engine | Time to finish | Peak memory |
|---|---|---|---|---|
| NVIDIA RTX 4090 | 30 s of music, 32-bit | Multimodal.cpp<br>audio.cpp<br>PyTorch | **3.13 s**<br>**3.13 s**<br>5.28 s | 22.1 GiB<br>21.8 GiB<br>**21.2 GiB** |
| NVIDIA RTX 4090 | 30 s of music, 16-bit | Multimodal.cpp<br>audio.cpp<br>PyTorch | 2.31 s<br>**2.04 s**<br>3.80 s | 14.5 GiB<br>**12.5 GiB**<br>14.2 GiB |
| NVIDIA RTX 4090 | 30 s of music, 8-bit | Multimodal.cpp<br>audio.cpp | 1.83 s<br>**1.69 s** | 9.9 GiB<br>**8.9 GiB** |
| Ryzen 9 9900X CPU, 16 threads | 10 s of music, 32-bit | Multimodal.cpp<br>audio.cpp<br>PyTorch | **19.7 s**<br>46.0 s<br>53.6 s | **19.4 GiB**<br>22.8 GiB<br>23.3 GiB |
| Ryzen 9 9900X CPU, 16 threads | 10 s of music, 16-bit | Multimodal.cpp<br>audio.cpp | **15.4 s**<br>25.2 s | **10.5 GiB**<br>13.1 GiB |
| Ryzen 9 9900X CPU, 16 threads | 10 s of music, 8-bit | Multimodal.cpp<br>audio.cpp | **11.4 s**<br>29.2 s | **6.4 GiB**<br>9.9 GiB |
