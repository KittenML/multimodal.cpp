# Whisper base benchmarks

[All benchmarks](../benchmarks.md) · [How we measured](../benchmarks.md#how-we-measured) · [Run this model](../models/whisper.md)

![Results of Whisper base on each device, for every engine](whisper-base.png)

## All results

| Device | Setup | Engine | Time to finish | RTF | Peak memory | Real-time users |
|---|---|---|---|---|---|---|
| EPYC CPU | 32-bit, beam 5 | Multimodal.cpp<br>CTranslate2<br>PyTorch | **1.02 s**<br>1.92 s<br>4.51 s | 0.10<br>0.17<br>0.33 | **425 MiB**<br>523 MiB<br>1.20 GiB | – |
| EPYC CPU | 16-bit, beam 5 | Multimodal.cpp | 1.07 s | 0.11 | 288 MiB | – |
| EPYC CPU | 8-bit, beam 5 | Multimodal.cpp | 978 ms | 0.11 | 227 MiB | – |
| EPYC CPU | 4-bit, beam 5 | Multimodal.cpp | 939 ms | 0.10 | 195 MiB | – |
| NVIDIA RTX 4090 | 32-bit, beam 5 | Multimodal.cpp<br>CTranslate2<br>PyTorch | **336 ms**<br>417 ms<br>1.22 s | 0.024<br>0.036<br>0.085 | 891 MiB<br>**823 MiB**<br>863 MiB | – |
| NVIDIA RTX 4090 | 32-bit, greedy | Multimodal.cpp<br>CTranslate2<br>PyTorch | **161 ms**<br>370 ms<br>579 ms | 0.011<br>0.032<br>0.044 | 855 MiB<br>**823 MiB**<br>1.18 GiB | – |
| NVIDIA RTX 4090 | 16-bit, beam 5 | Multimodal.cpp<br>whisper.cpp<br>CTranslate2<br>PyTorch | **293 ms**<br>615 ms<br>410 ms<br>1.55 s | 0.021<br>–<br>0.035<br>0.10 | 757 MiB<br>805 MiB<br>**669 MiB**<br>1.25 GiB | – |
| NVIDIA RTX 4090 | 16-bit, greedy | Multimodal.cpp<br>whisper.cpp<br>CTranslate2<br>PyTorch | **167 ms**<br>227 ms<br>378 ms<br>738 ms | 0.012<br>–<br>0.033<br>0.053 | 721 MiB<br>769 MiB<br>**669 MiB**<br>849 MiB | – |
| NVIDIA RTX 4090 | 8-bit, beam 5 | Multimodal.cpp<br>whisper.cpp | **382 ms**<br>615 ms | 0.025<br>– | **693 MiB**<br>745 MiB | – |
| NVIDIA RTX 4090 | 8-bit, greedy | Multimodal.cpp<br>whisper.cpp | **169 ms**<br>214 ms | 0.011<br>– | **657 MiB**<br>709 MiB | – |
| NVIDIA RTX 4090 | 4-bit, beam 5 | Multimodal.cpp<br>whisper.cpp | **304 ms**<br>596 ms | 0.022<br>– | **659 MiB**<br>711 MiB | – |
| NVIDIA RTX 4090 | 4-bit, greedy | Multimodal.cpp<br>whisper.cpp | **145 ms**<br>242 ms | 0.011<br>– | **623 MiB**<br>675 MiB | – |
| AMD Radeon RX 7900 XTX | 32-bit, beam 5 | Multimodal.cpp | 241 ms | – | – | – |
| AMD Radeon RX 7900 XTX | 16-bit, beam 5 | Multimodal.cpp | 147 ms | – | – | – |
| AMD Radeon RX 7900 XTX | 8-bit, beam 5 | Multimodal.cpp | 231 ms | – | – | – |
| AMD Radeon RX 7900 XTX | 4-bit, beam 5 | Multimodal.cpp | 244 ms | – | – | – |
| Apple M6 Mac CPU | 32-bit, beam 5 | Multimodal.cpp | 320 ms | – | – | – |
| Apple M6 Mac CPU | 16-bit, beam 5 | Multimodal.cpp | 284 ms | – | – | – |
| Apple M6 Mac CPU | 8-bit, beam 5 | Multimodal.cpp | 225 ms | – | – | – |
| Apple M6 Mac CPU | 4-bit, beam 5 | Multimodal.cpp | 281 ms | – | – | – |
| Apple M6 Mac GPU | 32-bit, beam 5 | Multimodal.cpp | 142 ms | – | – | – |
| Apple M6 Mac GPU | 16-bit, beam 5 | Multimodal.cpp | 127 ms | – | – | – |
| Apple M6 Mac GPU | 8-bit, beam 5 | Multimodal.cpp | 87.0 ms | – | – | – |
| Apple M6 Mac GPU | 4-bit, beam 5 | Multimodal.cpp | 82.0 ms | – | – | – |
