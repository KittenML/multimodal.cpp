# Cohere Transcribe 2.0 benchmarks

[All benchmarks](../benchmarks.md) · [How we measured](../benchmarks.md#how-we-measured) · [Run this model](../models/cohere-transcribe.md)

![Results of Cohere Transcribe 2.0 on each device, for every engine](cohere-transcribe-2-0.png)

## All results

| Device | Setup | Engine | Time to finish | Peak memory | Real-time users |
|---|---|---|---|---|---|
| Ryzen 9 7950X CPU | 16-bit | Multimodal.cpp<br>audio.cpp<br>PyTorch | **1.87 s**<br>2.80 s<br>2.33 s | **4.23 GiB**<br>4.50 GiB<br>4.90 GiB | **11**<br>6<br><8 |
| NVIDIA RTX 4090 | 16-bit | Multimodal.cpp<br>audio.cpp<br>PyTorch | **126 ms**<br>194 ms<br>546 ms | **4.55 GiB**<br>4.98 GiB<br>5.06 GiB | 215<br>129<br>**221** |
| NVIDIA RTX 4090 | word times, 205 to 208 s recordings, 16-bit | Multimodal.cpp<br>PyTorch | **567 ms**<br>969 ms | **5.00 GiB**<br>7.09 GiB | – |
| AMD Radeon RX 7900 XTX | 16-bit | Multimodal.cpp<br>audio.cpp<br>PyTorch | **216 ms**<br>355 ms<br>669 ms | **4.47 GiB**<br>4.70 GiB<br>4.85 GiB | **104**<br>56<br>– |
| Galaxy S25 | 8-bit | Multimodal.cpp<br>audio.cpp | **3.76 s**<br>5.46 s | 2.57 GiB<br>**2.49 GiB** | – |
| iPhone 17 Pro | 8-bit | Multimodal.cpp<br>audio.cpp | **728 ms**<br>890 ms | – | – |
| Apple M6 Mac CPU | 16-bit | Multimodal.cpp<br>audio.cpp<br>PyTorch | **2.63 s**<br>50.4 s<br>18.0 s | **4.15 GiB**<br>7.79 GiB<br>4.50 GiB | **6**<br>0<br>0 |
| Apple M6 Mac GPU | 16-bit | Multimodal.cpp<br>audio.cpp<br>PyTorch | **400 ms**<br>473 ms<br>580 ms | – | 50<br>44<br>**56+** |
