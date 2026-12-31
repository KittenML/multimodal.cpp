# VoxCPM2 benchmarks

[All benchmarks](../benchmarks.md) · [How we measured](../benchmarks.md#how-we-measured) · [Run this model](../models/voxcpm2.md)

![Results of VoxCPM2 on each device](voxcpm2.png)

## All results

| Device | Setup | Engine | Time to finish | Peak memory | Real-time users | Cold start |
|---|---|---|---|---|---|---|
| EPYC 7B13 CPU, 16 cores | 32-bit | Multimodal.cpp<br>PyTorch | **8.53 s**<br>24.5 s | **8.96 GiB**<br>15.0 GiB | 0<br>0 | **5.2 s**<br>38.4 s |
| EPYC 7B13 CPU, 16 cores | 16-bit, BF16 | Multimodal.cpp<br>audio.cpp<br>PyTorch | **7.35 s**<br>16.6 s<br>26.2 s | **4.70 GiB**<br>5.16 GiB<br>10.6 GiB | 0<br>0<br>0 | **3.9 s**<br>19.0 s<br>39.3 s |
| EPYC 7B13 CPU, 16 cores | 16-bit, F16 | Multimodal.cpp | 5.90 s | 4.70 GiB | 0 | 4.0 s |
| EPYC 7B13 CPU, 16 cores | 8-bit | Multimodal.cpp<br>audio.cpp | 7.11 s<br>7.04 s | **2.70 GiB**<br>3.25 GiB | 0<br>0 | **3.1 s**<br>11.6 s |
| NVIDIA RTX 4090 | 32-bit | Multimodal.cpp<br>PyTorch | **1.35 s**<br>4.15 s | **9.42 GiB**<br>12.2 GiB | **22**<br>1 | **3.3 s**<br>32.9 s |
| NVIDIA RTX 4090 | 16-bit, BF16 | Multimodal.cpp<br>audio.cpp<br>PyTorch | **878 ms**<br>905 ms<br>2.03 s | **5.16 GiB**<br>5.53 GiB<br>6.84 GiB | **32**<br>4<br>2 | **2.0 s**<br>4.5 s<br>40.6 s |
| NVIDIA RTX 4090 | 16-bit, F16 | Multimodal.cpp | 908 ms | 5.16 GiB | 32 | 2.6 s |
| NVIDIA RTX 4090 | 8-bit | Multimodal.cpp<br>audio.cpp | **781 ms**<br>855 ms | **3.17 GiB**<br>3.50 GiB | **36**<br>4 | **2.2 s**<br>3.4 s |
| AMD Radeon RX 7900 XTX | 32-bit | Multimodal.cpp<br>PyTorch | **4.25 s**<br>26.3 s | **9.33 GiB**<br>12.5 GiB | **3**<br>0 | **5.3 s**<br>50.9 s |
| AMD Radeon RX 7900 XTX | 16-bit, BF16 | Multimodal.cpp<br>audio.cpp<br>PyTorch | **1.90 s**<br>4.34 s<br>17.6 s | **5.07 GiB**<br>5.47 GiB<br>7.28 GiB | **13**<br>1<br>0 | **3.3 s**<br>8.9 s<br>42.9 s |
| AMD Radeon RX 7900 XTX | 16-bit, F16 | Multimodal.cpp | 2.24 s | 5.07 GiB | 12 | 3.4 s |
| AMD Radeon RX 7900 XTX | 8-bit | Multimodal.cpp<br>audio.cpp | **1.50 s**<br>3.78 s | **3.06 GiB**<br>3.61 GiB | **18**<br>1 | **2.3 s**<br>7.1 s |
