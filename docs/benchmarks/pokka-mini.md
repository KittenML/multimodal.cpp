# Pokka Mini benchmarks

[All benchmarks](../benchmarks.md) · [How we measured](../benchmarks.md#how-we-measured) · [Run this model](../models/pokka-mini.md)

![Results of Pokka Mini on each device, for every engine](pokka-mini.png)

## All results

| Device | Setup | Engine | Time to finish | Peak memory | Real-time users |
|---|---|---|---|---|---|
| Xeon Platinum 8488C CPU | 32-bit | Multimodal.cpp<br>audio.cpp<br>Original Python app | 435 ms<br>428 ms<br>**334 ms** | –<br>615 MiB<br>**482 MiB** | – |
| Xeon Platinum 8488C CPU | 16-bit | Multimodal.cpp<br>audio.cpp | **307 ms**<br>326 ms | –<br>410 MiB | – |
| Xeon Platinum 8488C CPU | 8-bit | Multimodal.cpp<br>audio.cpp<br>Original Python app | 276 ms<br>302 ms<br>**184 ms** | 284 MiB<br>336 MiB<br>**252 MiB** | – |
| NVIDIA RTX 4090 | 32-bit | Multimodal.cpp<br>audio.cpp<br>Original Python app | 95.3 ms<br>72.1 ms<br>**34.4 ms** | 915 MiB<br>863 MiB<br>**721 MiB** | – |
| NVIDIA RTX 4090 | 16-bit | Multimodal.cpp<br>audio.cpp | 85.6 ms<br>**62.7 ms** | 701 MiB<br>**665 MiB** | – |
| NVIDIA RTX 4090 | 8-bit | Multimodal.cpp<br>audio.cpp<br>Original Python app | 83.1 ms<br>62.6 ms<br>**25.2 ms** | 621 MiB<br>635 MiB<br>**589 MiB** | – |
| Apple M6 Mac CPU | 32-bit | Multimodal.cpp<br>Original Python app | 268 ms<br>**188 ms** | – | – |
| Apple M6 Mac CPU | 16-bit | Multimodal.cpp | 214 ms | – | – |
| Apple M6 Mac CPU | 8-bit | Multimodal.cpp<br>Original Python app | 172 ms<br>**129 ms** | – | – |
| Apple M6 Mac GPU | 32-bit | Multimodal.cpp<br>Original Python app | 224 ms<br>**96.0 ms** | – | – |
| Apple M6 Mac GPU | 16-bit | Multimodal.cpp | 154 ms | – | – |
| Apple M6 Mac GPU | 8-bit | Multimodal.cpp<br>Original Python app | 122 ms<br>**60.9 ms** | – | – |
