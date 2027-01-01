# Whisper large-v3-turbo benchmarks

[All benchmarks](../benchmarks.md) · [How we measured](../benchmarks.md#how-we-measured) · [Run this model](../models/whisper.md)

![Results of Whisper large-v3-turbo on each device](whisper-large-v3-turbo.png)

## All results

| Device | Setup | Engine | Time to finish | Peak memory | Real-time users |
|---|---|---|---|---|---|
| Ryzen 9 9950X CPU | 32-bit, greedy | Multimodal.cpp<br>audio.cpp<br>CTranslate2<br>PyTorch | **2.20 s**<br>3.11 s<br>2.44 s<br>2.57 s | 3.22 GiB<br>3.25 GiB<br>3.48 GiB<br>4.80 GiB | – |
| Ryzen 9 9950X CPU | 16-bit, greedy | Multimodal.cpp<br>audio.cpp<br>PyTorch | 1.28 s<br>2.41 s<br>**1.18 s** | **1.73 GiB**<br>1.93 GiB<br>3.49 GiB | – |
| Ryzen 9 9950X CPU | 8-bit, greedy | Multimodal.cpp<br>audio.cpp<br>CTranslate2 | 1.95 s<br>1.91 s<br>**1.65 s** | **1.02 GiB**<br>1.28 GiB<br>1.60 GiB | – |
| NVIDIA RTX 4090 | 16-bit, greedy | Multimodal.cpp<br>audio.cpp<br>CTranslate2<br>PyTorch | 87.3 ms<br>86.4 ms<br>111 ms<br>106 ms | 2.08 GiB<br>2.11 GiB<br>2.18 GiB<br>2.51 GiB | – |
| NVIDIA RTX 4090 | 16-bit, beam 5 | Multimodal.cpp<br>CTranslate2<br>PyTorch | **109 ms**<br>117 ms<br>196 ms | 2.14 GiB<br>2.18 GiB<br>2.38 GiB | – |
| AMD Radeon RX 7900 XTX | 32-bit | Multimodal.cpp<br>audio.cpp<br>CTranslate2<br>PyTorch | **299 ms**<br>912 ms<br>618 ms<br>535 ms | 4.33 GiB<br>**4.19 GiB**<br>4.77 GiB<br>5.47 GiB | 8+<br>4<br>8+<br>8+ |
| Galaxy S25 | 16-bit | Multimodal.cpp<br>audio.cpp | **7.16 s**<br>9.98 s | 1.72 GiB<br>1.72 GiB | 0<br>0 |
| iPhone 17 Pro | 16-bit | Multimodal.cpp<br>audio.cpp | **1.07 s**<br>1.13 s | – | 5<br>5 |
| Apple M6 Mac CPU | 32-bit, greedy, footprint / resident | Multimodal.cpp<br>audio.cpp<br>PyTorch | 2.18 s<br>5.06 s<br>**1.74 s** | **3.38 / 3.39 GiB**<br>3.76 / 5.29 GiB<br>4.72 / 4.77 GiB | – |
| Apple M6 Mac GPU | 32-bit, greedy, footprint / resident | Multimodal.cpp<br>audio.cpp<br>PyTorch | **556 ms**<br>720 ms<br>889 ms | **3.43 / 3.43 GiB**<br>3.68 / 5.19 GiB<br>5.60 / 4.90 GiB | **22**<br>16<br>9 |
| Apple M6 Mac GPU | 16-bit, greedy, footprint / resident | Multimodal.cpp<br>audio.cpp<br>PyTorch | 346 ms<br>561 ms<br>**320 ms** | 1.80 / 1.79 GiB<br>1.74 / 3.25 GiB<br>2.63 / 0.76 GiB | 33<br>19<br>**35** |

## Word timestamps

40 speech clips of 3 to 30 s, every engine at beam 5. The rows above use other clips, so the two tables do not compare.

| Device | Setup | Engine | Time to finish | Peak memory |
|---|---|---|---|---|
| NVIDIA RTX 4090 | 16-bit, transcript | Multimodal.cpp<br>CTranslate2<br>PyTorch | **87.9 ms**<br>142 ms<br>172 ms | 2.14 GiB<br>2.18 GiB<br>2.38 GiB |
| NVIDIA RTX 4090 | 16-bit, word timestamps | Multimodal.cpp<br>CTranslate2<br>PyTorch | **106 ms**<br>146 ms<br>304 ms | 2.14 GiB<br>2.18 GiB<br>2.65 GiB |
