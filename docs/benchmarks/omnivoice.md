# OmniVoice benchmarks

[All benchmarks](../benchmarks.md) · [How we measured](../benchmarks.md#how-we-measured) · [Run this model](../models/omnivoice.md)

![Results of OmniVoice on each device](omnivoice.png)

## All results

| Device | Setup | Engine | Time to finish | RTF | Peak memory | Real-time users |
|---|---|---|---|---|---|---|
| Ryzen 7 7700X CPU | 8-bit | Multimodal.cpp<br>audio.cpp<br>PyTorch | 16.7 s<br>17.0 s<br>**5.62 s** | 2.4<br>2.5<br>0.85 | 1.68 GiB<br>**1.63 GiB**<br>11.1 GiB | 0<br>0<br>**1** |
| NVIDIA RTX 4090 | 8-bit | Multimodal.cpp<br>audio.cpp<br>PyTorch | 304 ms<br>**260 ms**<br>272 ms | 0.054<br>0.046<br>0.055 | 1.94 GiB<br>1.91 GiB<br>2.98 GiB | 8<br>**11**<br>9 |
| AMD Radeon RX 7900 XTX | 8-bit | Multimodal.cpp<br>audio.cpp<br>PyTorch | 741 ms<br>**662 ms**<br>2.82 s | 0.12<br>0.11<br>0.43 | 1.77 GiB<br>1.75 GiB<br>2.72 GiB | 3<br>**4**<br>2 |
| Galaxy S25 | 8-bit | Multimodal.cpp<br>audio.cpp | 45.7 s<br>**43.4 s** | 10<br>9.9 | **1.49 GiB**<br>1.53 GiB | 0<br>0 |
| iPhone 17 Pro | 8-bit | Multimodal.cpp<br>audio.cpp | 10.6 s<br>10.6 s | 1.5<br>1.5 | **957 MiB**<br>1.59 GiB | – |
| Apple M6 Mac CPU | 8-bit | Multimodal.cpp<br>audio.cpp<br>PyTorch | 15.6 s<br>15.9 s<br>17.0 s | –<br>–<br>– | 2.00 GiB<br>1.99 GiB<br>2.00 GiB | 0<br>0<br>0 |
| Apple M6 Mac GPU | 8-bit | Multimodal.cpp<br>audio.cpp | 3.70 s<br>**1.93 s** | –<br>– | 1.88 GiB<br>1.88 GiB | 1<br>1 |
