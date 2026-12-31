# Chatterbox Multilingual benchmarks

[All benchmarks](../benchmarks.md) · [How we measured](../benchmarks.md#how-we-measured) · [Run this model](../models/chatterbox.md)

![Results of Chatterbox Multilingual on each device](chatterbox-multilingual.png)

## All results

| Device | Setup | Engine | Time to finish | Peak memory | Real-time users | Cold start |
|---|---|---|---|---|---|---|
| NVIDIA RTX 4090 | 32-bit | Multimodal.cpp<br>audio.cpp<br>PyTorch | **744 ms**<br>1.11 s<br>3.85 s | **3.66 GiB**<br>5.07 GiB<br>3.93 GiB | **4**<br>3<br>1 | **3.5 s**<br>7.3 s<br>28.1 s |
| NVIDIA RTX 4090 | 16-bit, BF16 | Multimodal.cpp<br>audio.cpp | **559 ms**<br>970 ms | **2.15 GiB**<br>3.69 GiB | **6**<br>3 | **3.1 s**<br>12.5 s |
| NVIDIA RTX 4090 | 16-bit, FP16 | Multimodal.cpp<br>audio.cpp | **570 ms**<br>943 ms | **2.12 GiB**<br>3.76 GiB | **5**<br>3 | **3.1 s**<br>5.2 s |
| NVIDIA RTX 4090 | 8-bit | Multimodal.cpp<br>audio.cpp | **510 ms**<br>931 ms | **1.49 GiB**<br>3.51 GiB | **6**<br>2 | **2.8 s**<br>4.2 s |
| EPYC 9R14 CPU, 16 cores | 32-bit | Multimodal.cpp<br>audio.cpp<br>PyTorch | **9.15 s**<br>20.4 s<br>13.4 s | **3.30 GiB**<br>5.28 GiB<br>6.79 GiB | 0<br>0<br>0 | **10.4 s**<br>44.4 s<br>27.7 s |
| EPYC 9R14 CPU, 16 cores | 16-bit, BF16 | Multimodal.cpp | 7.15 s | 1.76 GiB | 0 | 7.3 s |
| EPYC 9R14 CPU, 16 cores | 16-bit, FP16 | Multimodal.cpp<br>audio.cpp | **7.01 s**<br>18.6 s | **1.74 GiB**<br>4.37 GiB | 0<br>0 | **7.3 s**<br>20.8 s |
| EPYC 9R14 CPU, 16 cores | 8-bit | Multimodal.cpp<br>audio.cpp | **5.96 s**<br>15.6 s | **1.08 GiB**<br>3.62 GiB | 0<br>0 | **5.4 s**<br>15.6 s |
