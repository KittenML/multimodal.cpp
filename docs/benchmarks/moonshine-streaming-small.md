# Moonshine Streaming Small benchmarks

[All benchmarks](../benchmarks.md) · [How we measured](../benchmarks.md#how-we-measured) · [Run this model](../models/moonshine.md)

![Results of Moonshine Streaming Small on each device](moonshine-streaming-small.png)

## All results

| Device | Setup | Engine | Time to finish | RTF | Peak memory | Real-time users | Cold start |
|---|---|---|---|---|---|---|---|
| EPYC 9654 CPU | 32-bit | Multimodal.cpp<br>audio.cpp<br>PyTorch | **636 ms**<br>2.74 s<br>2.37 s | –<br>–<br>– | **746 MiB**<br>910 MiB<br>991 MiB | **36**<br>0<br>4 | **0.9 s**<br>1.9 s<br>6.1 s |
| EPYC 9654 CPU | 16-bit, F16 | Multimodal.cpp<br>audio.cpp<br>PyTorch | **521 ms**<br>1.78 s<br>8.76 s | –<br>–<br>– | **480 MiB**<br>609 MiB<br>1.08 GiB | **32**<br>4<br>0 | **0.5 s**<br>2.1 s<br>9.9 s |
| EPYC 9654 CPU | 16-bit, BF16 | Multimodal.cpp<br>PyTorch | **595 ms**<br>1.22 s | –<br>– | **502 MiB**<br>1.08 GiB | **31**<br>10 | **0.5 s**<br>5.1 s |
| EPYC 9654 CPU | 8-bit | Multimodal.cpp<br>audio.cpp<br>Original ONNX app | **546 ms**<br>2.14 s<br>2.26 s | –<br>–<br>– | **494 MiB**<br>606 MiB<br>782 MiB | 33<br>3<br>**42** | **0.8 s**<br>1.3 s<br>1.9 s |
| NVIDIA RTX 4090 | 32-bit | Multimodal.cpp<br>audio.cpp<br>PyTorch | **71.5 ms**<br>128 ms<br>660 ms | –<br>–<br>– | **1.05 GiB**<br>1.09 GiB<br>1.17 GiB | **812**<br>145<br>173 | **0.6 s**<br>1.0 s<br>6.8 s |
| NVIDIA RTX 4090 | 16-bit, F16 | Multimodal.cpp<br>audio.cpp<br>PyTorch | **62.9 ms**<br>103 ms<br>671 ms | –<br>–<br>– | **835 MiB**<br>901 MiB<br>867 MiB | **905**<br>169<br>342 | **0.5 s**<br>1.5 s<br>5.8 s |
| NVIDIA RTX 4090 | 16-bit, BF16 | Multimodal.cpp<br>PyTorch | **63.0 ms**<br>672 ms | –<br>– | **847 MiB**<br>867 MiB | **876**<br>220 | **0.6 s**<br>6.6 s |
| NVIDIA RTX 4090 | 8-bit | Multimodal.cpp<br>audio.cpp | **63.1 ms**<br>115 ms | –<br>– | **851 MiB**<br>891 MiB | **784**<br>153 | **0.6 s**<br>0.8 s |
| AMD Radeon RX 7900 XTX | 32-bit | Multimodal.cpp<br>audio.cpp<br>PyTorch | **125 ms**<br>169 ms<br>476 ms | –<br>–<br>– | **916 MiB**<br>1.02 GiB<br>1.22 GiB | **264**<br>60<br>12 | **1.0 s**<br>1.6 s<br>9.0 s |
| AMD Radeon RX 7900 XTX | 16-bit, F16 | Multimodal.cpp<br>audio.cpp<br>PyTorch | **117 ms**<br>161 ms<br>341 ms | –<br>–<br>– | **687 MiB**<br>741 MiB<br>927 MiB | **348**<br>59<br>10 | **0.9 s**<br>1.7 s<br>8.2 s |
| AMD Radeon RX 7900 XTX | 16-bit, BF16 | Multimodal.cpp<br>PyTorch | **119 ms**<br>361 ms | –<br>– | **715 MiB**<br>935 MiB | **339**<br>11 | **1.1 s**<br>8.4 s |
| AMD Radeon RX 7900 XTX | 8-bit | Multimodal.cpp<br>audio.cpp | **133 ms**<br>186 ms | –<br>– | **714 MiB**<br>769 MiB | **322**<br>56 | **1.2 s**<br>1.3 s |
| Galaxy S25 | 32-bit | Multimodal.cpp<br>audio.cpp | **1.10 s**<br>1.54 s | 0.054<br>0.077 | **686 MiB**<br>791 MiB | **9**<br>7 | **1.0 s**<br>1.4 s |
| iPhone 17 Pro | 32-bit | Multimodal.cpp<br>audio.cpp | **447 ms**<br>506 ms | –<br>– | **617 MiB**<br>763 MiB | – | **2.0 s**<br>2.1 s |
| iPhone 17 Pro | 16-bit, F16 | Multimodal.cpp<br>audio.cpp | **315 ms**<br>370 ms | –<br>– | **388 MiB**<br>664 MiB | – | 1.9 s<br>1.9 s |
| iPhone 17 Pro | 8-bit | Multimodal.cpp<br>audio.cpp<br>Original ONNX app | **257 ms**<br>310 ms<br>1.54 s | –<br>–<br>– | **400 MiB**<br>506 MiB<br>617 MiB | – | **1.9 s**<br>2.0 s<br>– |
| Apple M6 Mac CPU | 32-bit, footprint / resident | Multimodal.cpp<br>audio.cpp<br>PyTorch | **222 ms**<br>300 ms<br>355 ms | –<br>–<br>– | **188 / 722 MiB**<br>963 MiB / 1.49 GiB<br>571 MiB / 1.09 GiB | – | **0.4 s**<br>0.7 s<br>3.8 s |
| Apple M6 Mac GPU | 32-bit, footprint / with model files | Multimodal.cpp<br>audio.cpp<br>PyTorch | **195 ms**<br>221 ms<br>235 ms | –<br>–<br>– | **649 MiB / 1.12 GiB**<br>788 MiB / 1.25 GiB<br>1.51 / 1.51 GiB | – | **0.4 s**<br>0.6 s<br>3.7 s |
