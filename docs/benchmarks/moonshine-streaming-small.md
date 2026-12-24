# Moonshine Streaming Small benchmarks

[All benchmarks](../benchmarks.md) · [How we measured](../benchmarks.md#how-we-measured) · [Run this model](../models/moonshine.md)

![Results of Moonshine Streaming Small on each device, for every engine](moonshine-streaming-small.png)

## All results

| Device | Setup | Engine | Time to finish | Peak memory | Real-time users | Cold start |
|---|---|---|---|---|---|---|
| EPYC 9654 CPU | 32-bit | Multimodal.cpp<br>audio.cpp<br>PyTorch | **636 ms**<br>2.74 s<br>2.37 s | **746 MiB**<br>910 MiB<br>991 MiB | **36**<br>0<br>4 | **0.9 s**<br>1.9 s<br>6.1 s |
| EPYC 9654 CPU | 16-bit, F16 | Multimodal.cpp<br>audio.cpp<br>PyTorch | **521 ms**<br>1.78 s<br>8.76 s | **480 MiB**<br>609 MiB<br>1.08 GiB | **32**<br>4<br>0 | **0.5 s**<br>2.1 s<br>9.9 s |
| EPYC 9654 CPU | 16-bit, BF16 | Multimodal.cpp<br>PyTorch | **595 ms**<br>1.22 s | **502 MiB**<br>1.08 GiB | **31**<br>10 | **0.5 s**<br>5.1 s |
| EPYC 9654 CPU | 8-bit | Multimodal.cpp<br>audio.cpp<br>Original ONNX app | **546 ms**<br>2.14 s<br>2.26 s | **494 MiB**<br>606 MiB<br>782 MiB | 33<br>3<br>**42** | **0.8 s**<br>1.3 s<br>1.9 s |
| NVIDIA RTX 4090 | 32-bit | Multimodal.cpp<br>audio.cpp<br>PyTorch | **71.5 ms**<br>128 ms<br>660 ms | **1.05 GiB**<br>1.09 GiB<br>1.17 GiB | **812**<br>145<br>173 | **0.6 s**<br>1.0 s<br>6.8 s |
| NVIDIA RTX 4090 | 16-bit, F16 | Multimodal.cpp<br>audio.cpp<br>PyTorch | **62.9 ms**<br>103 ms<br>671 ms | **835 MiB**<br>901 MiB<br>867 MiB | **905**<br>169<br>342 | **0.5 s**<br>1.5 s<br>5.8 s |
| NVIDIA RTX 4090 | 16-bit, BF16 | Multimodal.cpp<br>PyTorch | **63.0 ms**<br>672 ms | **847 MiB**<br>867 MiB | **876**<br>220 | **0.6 s**<br>6.6 s |
| NVIDIA RTX 4090 | 8-bit | Multimodal.cpp<br>audio.cpp | **63.1 ms**<br>115 ms | **851 MiB**<br>891 MiB | **784**<br>153 | **0.6 s**<br>0.8 s |
| AMD Radeon RX 7900 XTX | 32-bit | Multimodal.cpp<br>audio.cpp<br>PyTorch | **125 ms**<br>169 ms<br>476 ms | **916 MiB**<br>1.02 GiB<br>1.22 GiB | **264**<br>60<br>12 | **1.0 s**<br>1.6 s<br>9.0 s |
| AMD Radeon RX 7900 XTX | 16-bit, F16 | Multimodal.cpp<br>audio.cpp<br>PyTorch | **117 ms**<br>161 ms<br>341 ms | **687 MiB**<br>741 MiB<br>927 MiB | **348**<br>59<br>10 | **0.9 s**<br>1.7 s<br>8.2 s |
| AMD Radeon RX 7900 XTX | 16-bit, BF16 | Multimodal.cpp<br>PyTorch | **119 ms**<br>361 ms | **715 MiB**<br>935 MiB | **339**<br>11 | **1.1 s**<br>8.4 s |
| AMD Radeon RX 7900 XTX | 8-bit | Multimodal.cpp<br>audio.cpp | **133 ms**<br>186 ms | **714 MiB**<br>769 MiB | **322**<br>56 | **1.2 s**<br>1.3 s |
