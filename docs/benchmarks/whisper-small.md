# Whisper small benchmarks

[All benchmarks](../benchmarks.md) · [How we measured](../benchmarks.md#how-we-measured) · [Run this model](../models/whisper.md)

![Results of Whisper small on each device, for every engine](whisper-small.png)

## All results

| Device | Setup | Engine | Time to finish | RTF | Peak memory | Real-time users |
|---|---|---|---|---|---|---|
| EPYC CPU | 32-bit, beam 5 | Multimodal.cpp<br>CTranslate2<br>PyTorch | **2.69 s**<br>3.80 s<br>8.55 s | 0.30<br>0.40<br>0.77 | **1.18 GiB**<br>1.29 GiB<br>2.42 GiB | – |
| EPYC CPU | 16-bit, beam 5 | Multimodal.cpp | 2.64 s | 0.32 | 750 MiB | – |
| EPYC CPU | 8-bit, beam 5 | Multimodal.cpp | 2.84 s | 0.34 | 542 MiB | – |
| EPYC CPU | 4-bit, beam 5 | Multimodal.cpp | 2.42 s | 0.28 | 431 MiB | – |
| NVIDIA RTX 4090 | 32-bit, beam 5 | Multimodal.cpp<br>CTranslate2<br>PyTorch | **354 ms**<br>552 ms<br>1.67 s | 0.027<br>0.048<br>0.12 | 1.62 GiB<br>**1.49 GiB**<br>1.64 GiB | – |
| NVIDIA RTX 4090 | 32-bit, greedy | Multimodal.cpp<br>CTranslate2<br>PyTorch | **225 ms**<br>465 ms<br>979 ms | 0.018<br>0.040<br>0.070 | 1.51 GiB<br>1.49 GiB<br>1.59 GiB | – |
| NVIDIA RTX 4090 | 16-bit, beam 5 | Multimodal.cpp<br>whisper.cpp<br>CTranslate2<br>PyTorch | **352 ms**<br>713 ms<br>500 ms<br>2.04 s | 0.025<br>–<br>0.045<br>0.14 | 1.17 GiB<br>1.24 GiB<br>**1.03 GiB**<br>1.67 GiB | – |
| NVIDIA RTX 4090 | 16-bit, greedy | Multimodal.cpp<br>whisper.cpp<br>CTranslate2<br>PyTorch | **204 ms**<br>267 ms<br>470 ms<br>1.37 s | 0.017<br>–<br>0.040<br>0.092 | 1.07 GiB<br>1.14 GiB<br>**1.03 GiB**<br>1.61 GiB | – |
| NVIDIA RTX 4090 | 8-bit, beam 5 | Multimodal.cpp<br>whisper.cpp | **448 ms**<br>792 ms | 0.031<br>– | **985 MiB**<br>1.03 GiB | – |
| NVIDIA RTX 4090 | 8-bit, greedy | Multimodal.cpp<br>whisper.cpp | **267 ms**<br>298 ms | 0.019<br>– | **877 MiB**<br>951 MiB | – |
| NVIDIA RTX 4090 | 4-bit, beam 5 | Multimodal.cpp<br>whisper.cpp | **436 ms**<br>748 ms | 0.030<br>– | **873 MiB**<br>947 MiB | – |
| NVIDIA RTX 4090 | 4-bit, greedy | Multimodal.cpp<br>whisper.cpp | **248 ms**<br>314 ms | 0.017<br>– | **765 MiB**<br>839 MiB | – |
| AMD Radeon RX 7900 XTX | 32-bit, beam 5 | Multimodal.cpp | 250 ms | – | – | – |
| AMD Radeon RX 7900 XTX | 16-bit, beam 5 | Multimodal.cpp | 295 ms | – | – | – |
| AMD Radeon RX 7900 XTX | 8-bit, beam 5 | Multimodal.cpp | 263 ms | – | – | – |
| AMD Radeon RX 7900 XTX | 4-bit, beam 5 | Multimodal.cpp | 221 ms | – | – | – |
| Apple M6 Mac CPU | 32-bit, beam 5 | Multimodal.cpp | 861 ms | – | – | – |
| Apple M6 Mac CPU | 16-bit, beam 5 | Multimodal.cpp | 803 ms | – | – | – |
| Apple M6 Mac CPU | 8-bit, beam 5 | Multimodal.cpp | 706 ms | – | – | – |
| Apple M6 Mac CPU | 4-bit, beam 5 | Multimodal.cpp | 866 ms | – | – | – |
| Apple M6 Mac GPU | 32-bit, beam 5 | Multimodal.cpp | 342 ms | – | – | – |
| Apple M6 Mac GPU | 16-bit, beam 5 | Multimodal.cpp | 242 ms | – | – | – |
| Apple M6 Mac GPU | 8-bit, beam 5 | Multimodal.cpp | 197 ms | – | – | – |
| Apple M6 Mac GPU | 4-bit, beam 5 | Multimodal.cpp | 179 ms | – | – | – |
