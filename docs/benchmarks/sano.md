# Sano benchmarks

[All benchmarks](../benchmarks.md) · [How we measured](../benchmarks.md#how-we-measured) · [Run this model](../models/sano.md)

![Results of Sano on each device](sano.png)

## All results

| Device | Setup | Engine | Time to finish | RTF | Peak memory | Real-time users |
|---|---|---|---|---|---|---|
| Ryzen 7 7700X CPU | 32-bit | Multimodal.cpp<br>audio.cpp<br>Original Python app | **28.4 ms**<br>345 ms<br>194 ms | 0.0038<br>0.044<br>0.025 | **214 MiB**<br>402 MiB<br>284 MiB | **160**<br>11<br>30 |
| AMD Radeon RX 7900 XTX | 32-bit | Multimodal.cpp<br>audio.cpp | **12.0 ms**<br>31.2 ms | 0.0018<br>0.0049 | 755 MiB<br>**663 MiB** | **416**<br>144 |
| Galaxy S25 | 32-bit | Multimodal.cpp<br>audio.cpp | **143 ms**<br>291 ms | –<br>– | **120 MiB**<br>277 MiB | **57**<br>12 |
| iPhone 17 Pro | 32-bit | Multimodal.cpp<br>audio.cpp | **70.8 ms**<br>112 ms | 0.0092<br>0.015 | 304 MiB<br>**76 MiB** | – |
| Apple M6 Mac CPU | 32-bit | Multimodal.cpp<br>audio.cpp<br>Original Python app | **25.8 ms**<br>108 ms<br>99.7 ms | –<br>–<br>– | **317 MiB**<br>425 MiB<br>958 MiB | **167**<br>34<br>96 |
