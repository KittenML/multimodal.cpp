# Whisper large-v3-turbo benchmarks

[All benchmarks](../benchmarks.md) · [How we measured](../benchmarks.md#how-we-measured) · [Run this model](../models/whisper.md)

![Results of Whisper large-v3-turbo on each device](whisper-large-v3-turbo.png)

## All results

| Device | Setup | Engine | Time to finish | Peak memory | Real-time users |
|---|---|---|---|---|---|
| Ryzen 9 9950X CPU | 32-bit, greedy | Multimodal.cpp<br>audio.cpp<br>PyTorch | 3.29 s<br>3.15 s<br>**2.85 s** | 3.37 GiB<br>**3.25 GiB**<br>4.99 GiB | – |
| Ryzen 9 9950X CPU | 16-bit, greedy | Multimodal.cpp<br>audio.cpp<br>PyTorch | 2.30 s<br>2.28 s<br>**1.33 s** | **1.88 GiB**<br>1.93 GiB<br>3.49 GiB | – |
| NVIDIA RTX 4090 | 16-bit, greedy | Multimodal.cpp<br>audio.cpp<br>PyTorch | 78.5 ms<br>**75.8 ms**<br>102 ms | 2.40 GiB<br>**2.11 GiB**<br>2.25 GiB | – |
| NVIDIA RTX 4090 | 16-bit, beam 5 | Multimodal.cpp<br>PyTorch | **97.8 ms**<br>186 ms | 2.45 GiB<br>**2.38 GiB** | – |
| AMD Radeon RX 7900 XTX | 32-bit | Multimodal.cpp<br>audio.cpp<br>CTranslate2<br>PyTorch | **299 ms**<br>912 ms<br>618 ms<br>535 ms | 4.33 GiB<br>**4.19 GiB**<br>4.77 GiB<br>5.47 GiB | 8+<br>4<br>8+<br>8+ |
| Galaxy S25 | 16-bit | Multimodal.cpp<br>audio.cpp | **7.16 s**<br>9.98 s | 1.72 GiB<br>1.72 GiB | 0<br>0 |
| iPhone 17 Pro | 16-bit | Multimodal.cpp<br>audio.cpp | **1.07 s**<br>1.13 s | – | 5<br>5 |
| Apple M6 Mac CPU | 32-bit, greedy | Multimodal.cpp<br>audio.cpp<br>PyTorch | 2.18 s<br>5.06 s<br>**1.74 s** | **3.38 GiB**<br>3.75 GiB<br>4.72 GiB | – |
| Apple M6 Mac GPU | 32-bit, greedy | Multimodal.cpp<br>audio.cpp<br>PyTorch | 842 ms<br>**741 ms**<br>941 ms | **3.42 GiB**<br>3.69 GiB<br>5.35 GiB | – |
| Apple M6 Mac GPU | 16-bit, greedy | Multimodal.cpp<br>audio.cpp<br>PyTorch | 659 ms<br>564 ms<br>**380 ms** | 1.78 GiB<br>**1.74 GiB**<br>4.72 GiB | – |

## Word timestamps

40 speech clips of 3 to 30 s, every engine at beam 5. The rows above use other clips, so the two tables do not compare.

| Device | Setup | Engine | Time to finish | Peak memory |
|---|---|---|---|---|
| NVIDIA RTX 4090 | 16-bit, transcript | Multimodal.cpp<br>CTranslate2<br>PyTorch | **146 ms**<br>258 ms<br>660 ms | 2.45 GiB<br>**2.18 GiB**<br>5.27 GiB |
| NVIDIA RTX 4090 | 16-bit, word timestamps | Multimodal.cpp<br>CTranslate2<br>PyTorch | **191 ms**<br>267 ms<br>762 ms | 2.45 GiB<br>**2.18 GiB**<br>5.61 GiB |
