# Cohere Transcribe 2.0 Nano benchmarks

[All benchmarks](../benchmarks.md) · [How we measured](../benchmarks.md#how-we-measured) · [Run this model](../models/cohere-transcribe.md)

![Results of Cohere Transcribe 2.0 Nano on each device, for every engine](cohere-transcribe-2-0-nano.png)

## All results

| Device | Setup | Engine | Time to finish | RTF | Peak memory | Real-time users |
|---|---|---|---|---|---|---|
| Ryzen 9 7950X CPU | 16-bit | Multimodal.cpp<br>audio.cpp<br>PyTorch | **484 ms**<br>830 ms<br>717 ms | 0.022<br>0.043<br>0.035 | **1.05 GiB**<br>1.22 GiB<br>2.05 GiB | **36**<br><23<br><28 |
| NVIDIA RTX 4090 | 16-bit | Multimodal.cpp<br>audio.cpp<br>PyTorch | **80.5 ms**<br>113 ms<br>289 ms | 0.0039<br>0.0052<br>– | **1.37 GiB**<br>1.67 GiB<br>1.70 GiB | **409**<br>278<br>– |
| NVIDIA RTX 4090 | word times, 205 to 208 s recordings, 16-bit | Multimodal.cpp<br>PyTorch | **371 ms**<br>939 ms | –<br>– | **1.62 GiB**<br>3.37 GiB | – |
| AMD Radeon RX 7900 XTX | 16-bit | Multimodal.cpp<br>audio.cpp<br>PyTorch | **125 ms**<br>213 ms<br>413 ms | 0.0060<br>0.011<br>– | **1.30 GiB**<br>1.55 GiB<br>1.33 GiB | **190**<br>100<br>– |
| AMD Radeon RX 7900 XTX | 16-bit, audio.cpp 8-bit | Multimodal.cpp<br>audio.cpp | – | –<br>– | 1.28 GiB<br>**1.19 GiB** | – |
| Galaxy S25 | 8-bit | Multimodal.cpp<br>audio.cpp | **572 ms**<br>910 ms | 0.037<br>0.064 | **739 MiB**<br>841 MiB | **15**<br>8 |
| iPhone 17 Pro | 8-bit | Multimodal.cpp<br>audio.cpp | **319 ms**<br>378 ms | –<br>– | – | **57**<br>45 |
| Apple M6 Mac CPU | 16-bit, footprint / resident | Multimodal.cpp<br>audio.cpp<br>PyTorch | **741 ms**<br>5.94 s<br>4.29 s | –<br>–<br>– | 682 MiB / 1.03 GiB<br>1.22 / 2.07 GiB<br>564 MiB / 1.54 GiB | **27**<br>1<br>– |
| Apple M6 Mac GPU | 16-bit | Multimodal.cpp<br>audio.cpp<br>PyTorch | **178 ms**<br>225 ms<br>288 ms | 0.0087<br>0.011<br>– | – | **118**<br>92<br>– |
