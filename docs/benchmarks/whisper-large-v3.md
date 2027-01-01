# Whisper large-v3 benchmarks

[All benchmarks](../benchmarks.md) · [How we measured](../benchmarks.md#how-we-measured) · [Run this model](../models/whisper.md)

![Results of Whisper large-v3 on each device, for every engine](whisper-large-v3.png)

## All results

| Device | Setup | Engine | Time to finish | RTF | Peak memory | Real-time users |
|---|---|---|---|---|---|---|
| EPYC CPU | 32-bit, beam 5 | Multimodal.cpp<br>CTranslate2<br>PyTorch | **11.1 s**<br>15.6 s<br>59.5 s | 1.7<br>2.4<br>6.9 | 6.67 GiB<br>6.67 GiB<br>9.07 GiB | – |
| EPYC CPU | 16-bit, beam 5 | Multimodal.cpp | 11.5 s | 1.8 | 3.80 GiB | – |
| EPYC CPU | 8-bit, beam 5 | Multimodal.cpp | 12.5 s | 1.9 | 2.47 GiB | – |
| EPYC CPU | 4-bit, beam 5 | Multimodal.cpp | 13.0 s | 1.7 | 1.76 GiB | – |
| NVIDIA RTX 4090 | 32-bit, beam 5 | Multimodal.cpp<br>CTranslate2<br>PyTorch | **610 ms**<br>1.01 s<br>3.21 s | 0.047<br>0.083<br>0.23 | 7.33 GiB<br>**6.93 GiB**<br>7.31 GiB | – |
| NVIDIA RTX 4090 | 32-bit, greedy | Multimodal.cpp<br>CTranslate2<br>PyTorch | **514 ms**<br>775 ms<br>2.18 s | 0.040<br>0.069<br>0.16 | 6.86 GiB<br>6.93 GiB<br>7.18 GiB | – |
| NVIDIA RTX 4090 | 16-bit, beam 5 | Multimodal.cpp<br>whisper.cpp<br>CTranslate2<br>PyTorch | **749 ms**<br>935 ms<br>901 ms<br>3.73 s | 0.050<br>–<br>0.074<br>0.28 | 4.46 GiB<br>4.32 GiB<br>**3.78 GiB**<br>7.52 GiB | – |
| NVIDIA RTX 4090 | 16-bit, greedy | Multimodal.cpp<br>whisper.cpp<br>CTranslate2<br>PyTorch | 481 ms<br>**415 ms**<br>753 ms<br>2.79 s | 0.037<br>–<br>0.064<br>0.20 | 4.00 GiB<br>3.85 GiB<br>**3.75 GiB**<br>6.95 GiB | – |
| NVIDIA RTX 4090 | 8-bit, beam 5 | Multimodal.cpp<br>whisper.cpp | **863 ms**<br>1.03 s | 0.061<br>– | 3.12 GiB<br>**2.97 GiB** | – |
| NVIDIA RTX 4090 | 8-bit, greedy | Multimodal.cpp<br>whisper.cpp | 535 ms<br>**495 ms** | 0.044<br>– | 2.65 GiB<br>**2.50 GiB** | – |
| NVIDIA RTX 4090 | 4-bit, beam 5 | Multimodal.cpp<br>whisper.cpp | **751 ms**<br>957 ms | 0.059<br>– | 2.41 GiB<br>**2.26 GiB** | – |
| NVIDIA RTX 4090 | 4-bit, greedy | Multimodal.cpp<br>whisper.cpp | 556 ms<br>**472 ms** | 0.040<br>– | 1.94 GiB<br>**1.79 GiB** | – |
| AMD Radeon RX 7900 XTX | 32-bit, beam 5 | Multimodal.cpp | 713 ms | – | – | – |
| AMD Radeon RX 7900 XTX | 16-bit, beam 5 | Multimodal.cpp | 547 ms | – | – | – |
| AMD Radeon RX 7900 XTX | 8-bit, beam 5 | Multimodal.cpp | 501 ms | – | – | – |
| AMD Radeon RX 7900 XTX | 4-bit, beam 5 | Multimodal.cpp | 508 ms | – | – | – |
| Apple M6 Mac CPU | 4-bit, beam 5 | Multimodal.cpp | 4.62 s | – | – | – |
| Apple M6 Mac GPU | 16-bit, beam 5 | Multimodal.cpp | 855 ms | – | – | – |
| Apple M6 Mac GPU | 4-bit, beam 5 | Multimodal.cpp | 658 ms | – | – | – |
