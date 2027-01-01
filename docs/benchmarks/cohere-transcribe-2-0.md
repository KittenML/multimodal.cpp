# Cohere Transcribe 2.0 benchmarks

[All benchmarks](../benchmarks.md) · [How we measured](../benchmarks.md#how-we-measured) · [Run this model](../models/cohere-transcribe.md)

![Results of Cohere Transcribe 2.0 on each device, for every engine](cohere-transcribe-2-0.png)

## All results

| Device | Setup | Engine | Time to finish | RTF | Peak memory | Real-time users |
|---|---|---|---|---|---|---|
| Ryzen 9 7950X CPU | 16-bit | Multimodal.cpp<br>audio.cpp<br>PyTorch | **1.30 s**<br>2.44 s<br>1.64 s | 0.059<br>0.13<br>0.082 | **4.24 GiB**<br>4.50 GiB<br>5.24 GiB | **11**<br>6<br><8 |
| NVIDIA RTX 4090 | 16-bit | Multimodal.cpp<br>audio.cpp<br>PyTorch | **126 ms**<br>194 ms<br>546 ms | 0.0061<br>0.0088<br>– | **4.55 GiB**<br>4.98 GiB<br>5.06 GiB | 215<br>129<br>**221** |
| NVIDIA RTX 4090 | word times, 205 to 208 s recordings, 16-bit | Multimodal.cpp<br>PyTorch | **567 ms**<br>969 ms | –<br>– | **5.00 GiB**<br>7.09 GiB | – |
| AMD Radeon RX 7900 XTX | 16-bit | Multimodal.cpp<br>audio.cpp<br>PyTorch | **216 ms**<br>355 ms<br>669 ms | 0.010<br>0.018<br>– | **4.47 GiB**<br>4.70 GiB<br>4.85 GiB | **104**<br>56<br>– |
| Galaxy S25 | 8-bit | Multimodal.cpp<br>audio.cpp | **2.98 s**<br>3.89 s | 0.19<br>0.27 | 2.58 GiB<br>2.53 GiB | **3**<br>2 |
| iPhone 17 Pro | 8-bit | Multimodal.cpp<br>audio.cpp | **728 ms**<br>890 ms | –<br>– | – | – |
| Apple M6 Mac CPU | 16-bit, footprint / resident | Multimodal.cpp<br>audio.cpp<br>PyTorch | **3.20 s**<br>31.1 s<br>18.3 s | –<br>–<br>– | 2.54 / 4.18 GiB<br>4.39 / 8.20 GiB<br>552 MiB / 4.67 GiB | **3**<br>0<br>– |
| Apple M6 Mac GPU | 16-bit | Multimodal.cpp<br>audio.cpp<br>PyTorch | **400 ms**<br>473 ms<br>580 ms | 0.020<br>0.023<br>– | – | 50<br>44<br>**56+** |
