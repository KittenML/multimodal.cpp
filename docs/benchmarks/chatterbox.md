# Chatterbox benchmarks

[All benchmarks](../benchmarks.md) · [How we measured](../benchmarks.md#how-we-measured) · [Run this model](../models/chatterbox.md)

![Results of Chatterbox on each device](chatterbox.png)

## All results

| Device | Setup | Engine | Time to finish | Peak memory | Real-time users | Cold start |
|---|---|---|---|---|---|---|
| NVIDIA RTX 4090 | 32-bit | Multimodal.cpp<br>audio.cpp<br>PyTorch | **739 ms**<br>1.09 s<br>3.78 s | **3.64 GiB**<br>4.95 GiB<br>3.93 GiB | **4**<br>2<br>1 | **2.5 s**<br>7.1 s<br>27.5 s |
| NVIDIA RTX 4090 | 16-bit, BF16 | Multimodal.cpp<br>audio.cpp | **568 ms**<br>890 ms | **2.11 GiB**<br>3.50 GiB | **5**<br>3 | **1.9 s**<br>12.3 s |
| NVIDIA RTX 4090 | 16-bit, FP16 | Multimodal.cpp<br>audio.cpp | **566 ms**<br>942 ms | **2.12 GiB**<br>3.78 GiB | **5**<br>3 | **2.0 s**<br>5.2 s |
| NVIDIA RTX 4090 | 8-bit | Multimodal.cpp<br>audio.cpp | **495 ms**<br>875 ms | **1.48 GiB**<br>3.27 GiB | **5**<br>3 | **1.7 s**<br>4.1 s |
| EPYC 9R14 CPU, 16 cores | 32-bit | Multimodal.cpp<br>audio.cpp<br>PyTorch | **9.06 s**<br>19.3 s<br>13.6 s | **3.26 GiB**<br>5.38 GiB<br>6.72 GiB | 0<br>0<br>0 | **9.6 s**<br>43.1 s<br>25.4 s |
| EPYC 9R14 CPU, 16 cores | 16-bit, BF16 | Multimodal.cpp | 6.85 s | 1.74 GiB | 0 | 6.4 s |
| EPYC 9R14 CPU, 16 cores | 16-bit, FP16 | Multimodal.cpp<br>audio.cpp | **7.06 s**<br>18.1 s | **1.73 GiB**<br>3.89 GiB | 0<br>0 | **6.5 s**<br>20.2 s |
| EPYC 9R14 CPU, 16 cores | 8-bit | Multimodal.cpp<br>audio.cpp | **5.70 s**<br>14.6 s | **1.06 GiB**<br>3.37 GiB | 0<br>0 | **4.9 s**<br>14.6 s |
