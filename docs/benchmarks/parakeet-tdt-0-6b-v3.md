# Parakeet TDT 0.6B v3 benchmarks

[All benchmarks](../benchmarks.md) · [How we measured](../benchmarks.md#how-we-measured) · [Run this model](../models/parakeet.md)

![Results of Parakeet TDT 0.6B v3 on each device, for every engine](parakeet-tdt-0-6b-v3.png)

## All results

| Device | Setup | Engine | Time to finish | RTF | Peak memory | Real-time users |
|---|---|---|---|---|---|---|
| Ryzen 5 3600 CPU | 32-bit | Multimodal.cpp<br>audio.cpp<br>PyTorch | **1.17 s**<br>1.64 s<br>1.64 s | –<br>–<br>– | **2.51 GiB**<br>3.74 GiB<br>5.92 GiB | 2<br>2<br>2 |
| NVIDIA RTX 4090 | 32-bit | Multimodal.cpp<br>audio.cpp<br>PyTorch | **46.9 ms**<br>59.3 ms<br>93.6 ms | –<br>–<br>– | 2.91 GiB<br>2.94 GiB<br>5.42 GiB | **65**<br>16<br>56 |
| AMD Radeon RX 7900 XTX | 32-bit | Multimodal.cpp<br>audio.cpp<br>PyTorch | 258 ms<br>361 ms<br>**250 ms** | 0.013<br>0.020<br>0.014 | **2.74 GiB**<br>2.81 GiB<br>5.38 GiB | **91**<br>11<br>54 |
| Galaxy S25 | 32-bit | Multimodal.cpp<br>audio.cpp | **1.21 s**<br>1.59 s | 0.078<br>– | **2.52 GiB**<br>4.02 GiB | **7**<br>6 |
| iPhone 17 Pro | 32-bit | Multimodal.cpp<br>audio.cpp | 166 ms<br>169 ms | –<br>– | **2.44 GiB**<br>2.60 GiB | 48<br>**48+** |
| iPhone 17 Pro Max | 32-bit | Multimodal.cpp<br>audio.cpp | **164 ms**<br>182 ms | –<br>– | **2.43 GiB**<br>2.60 GiB | – |
| Apple M6 Mac CPU | 32-bit | Multimodal.cpp<br>audio.cpp<br>PyTorch | **408 ms**<br>786 ms<br>554 ms | 0.020<br>0.039<br>0.040 | **2.52 GiB**<br>5.32 GiB<br>5.50 GiB | **13**<br>7<br>6 |
| Apple M6 Mac GPU | 32-bit | Multimodal.cpp<br>audio.cpp<br>PyTorch | **119 ms**<br>125 ms<br>249 ms | –<br>–<br>– | **2.42 GiB**<br>3.12 GiB<br>6.87 GiB | **158**<br>145<br>92 |

## Word timestamps

40 speech clips of 3 to 30 s.

| Device | Setup | Engine | Time to finish | Peak memory |
|---|---|---|---|---|
| NVIDIA RTX 4090 | 32-bit, transcript | Multimodal.cpp<br>PyTorch | **40.6 ms**<br>117 ms | **2.94 GiB**<br>3.06 GiB |
| NVIDIA RTX 4090 | 32-bit, word timestamps | Multimodal.cpp<br>PyTorch | **41.5 ms**<br>93.4 ms | **2.95 GiB**<br>3.14 GiB |
| NVIDIA RTX 4090 | 8-bit, word timestamps | Multimodal.cpp | 42.3 ms | 1.26 GiB |
