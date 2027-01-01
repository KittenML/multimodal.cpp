# Nemotron 3 Diarization benchmarks

[All benchmarks](../benchmarks.md) · [How we measured](../benchmarks.md#how-we-measured) · [Run this model](../models/nemotron-diar.md)

![Results of Nemotron 3 Diarization on each device, for every engine](nemotron-3-diarization.png)

## All results

| Device | Setup | Engine | Time to finish | RTF | Peak memory | Real-time users |
|---|---|---|---|---|---|---|
| Ryzen 9 7950X3D CPU, 8 cores | 100 s, 32-bit | Multimodal.cpp<br>audio.cpp<br>PyTorch | **675 ms**<br>2.09 s<br>702 ms | –<br>–<br>– | **497 MiB**<br>525 MiB<br>1.01 GiB | **325**<br>100<br>282 |
| Ryzen 9 7950X3D CPU, 8 cores | 100 s, low latency, 32-bit | Multimodal.cpp<br>audio.cpp<br>PyTorch | **13.9 s**<br>65.1 s<br>16.8 s | –<br>–<br>– | 459 MiB<br>453 MiB<br>900 MiB | **5**<br>1<br>4 |
| Ryzen 9 7950X3D CPU, 8 cores | 100 s, 16-bit, BF16 | Multimodal.cpp<br>audio.cpp<br>PyTorch | 541 ms<br>1.54 s<br>**463 ms** | –<br>–<br>– | **314 MiB**<br>349 MiB<br>954 MiB | 374<br>152<br>**473** |
| Ryzen 9 7950X3D CPU, 8 cores | 100 s, low latency, 16-bit, BF16 | Multimodal.cpp<br>audio.cpp<br>PyTorch | 10.9 s<br>46.8 s<br>**10.3 s** | –<br>–<br>– | 269 MiB<br>**255 MiB**<br>1.65 GiB | 7<br>–<br>7 |
| Ryzen 9 7950X3D CPU, 8 cores | 100 s, 16-bit, F16 | Multimodal.cpp<br>audio.cpp<br>PyTorch | **719 ms**<br>2.06 s<br>3.62 s | –<br>–<br>– | **309 MiB**<br>339 MiB<br>955 MiB | **271**<br>99<br>67 |
| Ryzen 9 7950X3D CPU, 8 cores | 100 s, low latency, 16-bit, F16 | Multimodal.cpp<br>audio.cpp<br>PyTorch | **14.6 s**<br>63.4 s<br>75.5 s | –<br>–<br>– | 272 MiB<br>**265 MiB**<br>955 MiB | – |
| Ryzen 9 7950X3D CPU, 8 cores | 100 s, 8-bit | Multimodal.cpp<br>audio.cpp | **670 ms**<br>1.37 s | –<br>– | **222 MiB**<br>249 MiB | **319**<br>175 |
| Ryzen 9 7950X3D CPU, 8 cores | 100 s, low latency, 8-bit | Multimodal.cpp<br>audio.cpp | **13.4 s**<br>41.4 s | –<br>– | 187 MiB<br>**166 MiB** | – |
| NVIDIA RTX 4090 | 60 s, 32-bit | Multimodal.cpp<br>audio.cpp<br>PyTorch | **40.2 ms**<br>105 ms<br>66.9 ms | –<br>–<br>– | 868 MiB<br>**820 MiB**<br>994 MiB | **5479**<br>3625<br>1874 |
| NVIDIA RTX 4090 | 60 s, low latency, 32-bit | Multimodal.cpp<br>audio.cpp<br>PyTorch | **345 ms**<br>604 ms<br>635 ms | –<br>–<br>– | 848 MiB<br>854 MiB<br>996 MiB | **231**<br>55<br>55 |
| NVIDIA RTX 4090 | 60 s, 16-bit, BF16 | Multimodal.cpp<br>audio.cpp<br>PyTorch | **33.2 ms**<br>105 ms<br>67.5 ms | –<br>–<br>– | 644 MiB<br>640 MiB<br>748 MiB | **4256**<br>3544<br>895 |
| NVIDIA RTX 4090 | 60 s, low latency, 16-bit, BF16 | Multimodal.cpp<br>audio.cpp<br>PyTorch | **341 ms**<br>507 ms<br>688 ms | –<br>–<br>– | **620 MiB**<br>706 MiB<br>744 MiB | **255**<br>97<br>48 |
| NVIDIA RTX 4090 | 60 s, 16-bit, F16 | Multimodal.cpp<br>audio.cpp<br>PyTorch | **32.6 ms**<br>112 ms<br>69.2 ms | –<br>–<br>– | 694 MiB<br>**638 MiB**<br>748 MiB | **4397**<br>712<br>1430 |
| NVIDIA RTX 4090 | 60 s, low latency, 16-bit, F16 | Multimodal.cpp<br>audio.cpp<br>PyTorch | **317 ms**<br>517 ms<br>692 ms | –<br>–<br>– | **662 MiB**<br>704 MiB<br>744 MiB | **255**<br>99<br>16 |
| NVIDIA RTX 4090 | 60 s, 8-bit | Multimodal.cpp<br>audio.cpp | **43.6 ms**<br>103 ms | –<br>– | 606 MiB<br>**588 MiB** | **4397**<br>1211 |
| NVIDIA RTX 4090 | 60 s, low latency, 8-bit | Multimodal.cpp<br>audio.cpp | **398 ms**<br>606 ms | –<br>– | **576 MiB**<br>588 MiB | **255**<br>142 |
| AMD Radeon RX 7900 XTX | low latency, 16-bit, BF16 | Multimodal.cpp<br>audio.cpp<br>PyTorch | – | –<br>–<br>– | – | **85**<br>35<br>42 |
| AMD Radeon RX 7900 XTX | 16-bit, F16 | Multimodal.cpp<br>audio.cpp<br>PyTorch | – | –<br>–<br>– | – | **2192**<br>438<br>1538 |
| AMD Radeon RX 7900 XTX | low latency, 16-bit, F16 | Multimodal.cpp<br>audio.cpp<br>PyTorch | – | –<br>–<br>– | – | **90**<br>17<br>21 |
| AMD Radeon RX 7900 XTX | 8-bit | Multimodal.cpp<br>audio.cpp | – | –<br>– | – | **2200**<br>419 |
| AMD Radeon RX 7900 XTX | low latency, 8-bit | Multimodal.cpp<br>audio.cpp | – | –<br>– | – | **106**<br>45 |
| AMD Radeon RX 7900 XT | 60 s, 32-bit | Multimodal.cpp<br>audio.cpp<br>PyTorch | **89.5 ms**<br>231 ms<br>173 ms | –<br>–<br>– | **682 MiB**<br>707 MiB<br>976 MiB | **1697**<br>447<br>576 |
| AMD Radeon RX 7900 XT | 60 s, low latency, 32-bit | Multimodal.cpp<br>audio.cpp<br>PyTorch | **1.31 s**<br>3.82 s<br>2.42 s | –<br>–<br>– | **647 MiB**<br>685 MiB<br>1.20 GiB | **59**<br>15<br>17 |
| AMD Radeon RX 7900 XT | 60 s, 16-bit, BF16 | Multimodal.cpp<br>audio.cpp<br>PyTorch | **65.8 ms**<br>133 ms<br>83.1 ms | –<br>–<br>– | **500 MiB**<br>549 MiB<br>683 MiB | **1523**<br>593<br>617 |
| AMD Radeon RX 7900 XT | 60 s, low latency, 16-bit, BF16 | Multimodal.cpp<br>audio.cpp<br>PyTorch | **747 ms**<br>1.57 s<br>1.07 s | –<br>–<br>– | **459 MiB**<br>531 MiB<br>784 MiB | – |
| AMD Radeon RX 7900 XT | 60 s, 16-bit, F16 | Multimodal.cpp<br>audio.cpp<br>PyTorch | **64.8 ms**<br>127 ms<br>81.7 ms | –<br>–<br>– | **500 MiB**<br>545 MiB<br>679 MiB | – |
| AMD Radeon RX 7900 XT | 60 s, low latency, 16-bit, F16 | Multimodal.cpp<br>audio.cpp<br>PyTorch | **740 ms**<br>1.55 s<br>1.05 s | –<br>–<br>– | **459 MiB**<br>527 MiB<br>779 MiB | – |
| AMD Radeon RX 7900 XT | 60 s, 8-bit | Multimodal.cpp<br>audio.cpp | **66.0 ms**<br>129 ms | –<br>– | **413 MiB**<br>461 MiB | – |
| AMD Radeon RX 7900 XT | 60 s, low latency, 8-bit | Multimodal.cpp<br>audio.cpp | **743 ms**<br>1.40 s | –<br>– | **379 MiB**<br>440 MiB | – |
| Galaxy S25 | 60 s, 32-bit | Multimodal.cpp<br>audio.cpp | **2.29 s**<br>2.67 s | –<br>– | **448 MiB**<br>479 MiB | **36**<br>32 |
| iPhone 17 Pro | 60 s, 32-bit | Multimodal.cpp<br>audio.cpp | **187 ms**<br>348 ms | –<br>– | **445 MiB**<br>536 MiB | – |
| iPhone 17 Pro | 60 s, 16-bit, F16 | Multimodal.cpp<br>audio.cpp | **170 ms**<br>345 ms | –<br>– | **260 MiB**<br>347 MiB | – |
| iPhone 17 Pro | 60 s, 16-bit, BF16 | Multimodal.cpp<br>audio.cpp | **191 ms**<br>364 ms | –<br>– | **255 MiB**<br>347 MiB | – |
| iPhone 17 Pro | 60 s, 8-bit | Multimodal.cpp<br>audio.cpp | **176 ms**<br>347 ms | –<br>– | **170 MiB**<br>259 MiB | – |
| Apple M6 Mac CPU | 60 s, 32-bit, footprint / resident | Multimodal.cpp<br>audio.cpp<br>PyTorch | **287 ms**<br>1.29 s<br>319 ms | –<br>–<br>– | **78 / 467 MiB**<br>517 / 638 MiB<br>412 / 865 MiB | **500**<br>86<br>456 |
| Apple M6 Mac GPU | 60 s, 32-bit, footprint / with model files | Multimodal.cpp<br>audio.cpp<br>PyTorch | **69.1 ms**<br>196 ms<br>116 ms | –<br>–<br>– | **79 / 458 MiB**<br>534 / 534 MiB<br>909 / 909 MiB | – |
