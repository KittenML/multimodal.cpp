# Pokka Mini benchmarks

[All benchmarks](../benchmarks.md) · [How we measured](../benchmarks.md#how-we-measured) · [Run this model](../models/pokka-mini.md)

![Results of Pokka Mini on each device, for every engine](pokka-mini.png)

## All results

| Device | Setup | Engine | Time to finish | Peak memory | Real-time users |
|---|---|---|---|---|---|
| Xeon Platinum 8488C CPU | 32-bit | Multimodal.cpp<br>audio.cpp<br>Original Python app | 343 ms<br>448 ms<br>**320 ms** | 587 MiB<br>618 MiB<br>**482 MiB** | – |
| Xeon Platinum 8488C CPU | 16-bit | Multimodal.cpp<br>audio.cpp | **272 ms**<br>329 ms | **362 MiB**<br>407 MiB | – |
| Xeon Platinum 8488C CPU | 8-bit | Multimodal.cpp<br>audio.cpp<br>Original Python app | 179 ms<br>276 ms<br>**157 ms** | 289 MiB<br>335 MiB<br>**252 MiB** | – |
| NVIDIA RTX 4090 | 32-bit | Multimodal.cpp<br>audio.cpp<br>Original Python app | 44.2 ms<br>73.6 ms<br>**32.9 ms** | 897 MiB<br>863 MiB<br>**721 MiB** | – |
| NVIDIA RTX 4090 | 16-bit | Multimodal.cpp<br>audio.cpp | **40.2 ms**<br>67.2 ms | 679 MiB<br>**665 MiB** | – |
| NVIDIA RTX 4090 | 8-bit | Multimodal.cpp<br>audio.cpp<br>Original Python app | 47.4 ms<br>66.2 ms<br>**26.5 ms** | 645 MiB<br>635 MiB<br>**589 MiB** | – |
| Apple M6 Mac CPU | 32-bit | Multimodal.cpp<br>Original Python app | 230 ms<br>**187 ms** | – | – |
| Apple M6 Mac CPU | 16-bit | Multimodal.cpp | 194 ms | – | – |
| Apple M6 Mac CPU | 8-bit | Multimodal.cpp<br>Original Python app | 135 ms<br>**128 ms** | – | – |
| Apple M6 Mac GPU | 32-bit | Multimodal.cpp<br>Original Python app | 194 ms<br>**95.3 ms** | – | – |
| Apple M6 Mac GPU | 16-bit | Multimodal.cpp | 125 ms | – | – |
| Apple M6 Mac GPU | 8-bit | Multimodal.cpp<br>Original Python app | 93.0 ms<br>**61.0 ms** | – | – |
