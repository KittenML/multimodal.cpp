# Drama3 Small benchmarks

[All benchmarks](../benchmarks.md) · [How we measured](../benchmarks.md#how-we-measured) · [Run this model](../models/drama.md)

![Results of Drama3 Small on each device](drama3-small.png)

## All results

| Device | Setup | Engine | Time to finish | RTF | Peak memory | Real-time users |
|---|---|---|---|---|---|---|
| Ryzen 7 7700X CPU | 3-bit | Multimodal.cpp<br>audio.cpp | **18.9 s**<br>19.8 s | 1.9<br>2.1 | 11.3 GiB<br>11.2 GiB | 0<br>0 |
| NVIDIA RTX 4090 | 3-bit | Multimodal.cpp<br>audio.cpp | 2.76 s<br>**2.25 s** | 0.32<br>0.27 | 10.0 GiB<br>9.93 GiB | **2**<br>1 |
| AMD Radeon RX 7900 XTX | 3-bit | Multimodal.cpp<br>audio.cpp | 7.27 s<br>**5.75 s** | 0.77<br>0.48 | **10.5 GiB**<br>11.1 GiB | 1<br>1 |
| Apple M6 Mac CPU | 3-bit | Multimodal.cpp<br>audio.cpp | **11.3 s**<br>14.7 s | –<br>– | 16.5 GiB<br>**12.3 GiB** | 0<br>0 |
| Apple M6 Mac GPU | 3-bit | Multimodal.cpp<br>audio.cpp | 9.02 s<br>**7.83 s** | –<br>– | 10.4 GiB<br>10.4 GiB | 1<br>1 |
