# WeSpeaker ResNet34-LM benchmarks

[All benchmarks](../benchmarks.md) · [How we measured](../benchmarks.md#how-we-measured) · [Run this model](../models/wespeaker.md)

![Results of WeSpeaker ResNet34-LM on each device](wespeaker-resnet34-lm.png)

## All results

| Device | Setup | Engine | Time to finish | RTF | Peak memory | Real-time users | Cold start |
|---|---|---|---|---|---|---|---|
| EPYC 9V74 CPU | 32-bit | Multimodal.cpp<br>audio.cpp<br>ONNX Runtime<br>PyTorch | **67.3 ms**<br>838 ms<br>127 ms<br>458 ms | –<br>–<br>–<br>– | **223 MiB**<br>417 MiB<br>556 MiB<br>895 MiB | 272<br>23<br>184<br>**275** | **0.2 s**<br>0.4 s<br>3.8 s<br>13.2 s |
| EPYC 9V74 CPU | 30 s clip, 32-bit | Multimodal.cpp<br>audio.cpp<br>ONNX Runtime<br>PyTorch | **129 ms**<br>1.57 s<br>222 ms<br>895 ms | –<br>–<br>–<br>– | – | – | – |
| EPYC 9V74 CPU | 16-bit | Multimodal.cpp<br>PyTorch | **45.6 ms**<br>495 ms | –<br>– | **206 MiB**<br>851 MiB | **394**<br>265 | **0.2 s**<br>12.1 s |
| EPYC 9V74 CPU | 30 s clip, 16-bit | Multimodal.cpp<br>PyTorch | **79.9 ms**<br>861 ms | –<br>– | – | – | – |
| NVIDIA RTX 4090 | 32-bit | Multimodal.cpp<br>audio.cpp<br>ONNX Runtime<br>PyTorch | **14.8 ms**<br>62.2 ms<br>29.1 ms<br>17.6 ms | –<br>–<br>–<br>– | **535 MiB**<br>825 MiB<br>683 MiB<br>1.20 GiB | 2748<br>1638<br>**2784**<br>259 | 0.6 s<br>0.6 s<br>2.9 s<br>8.2 s |
| NVIDIA RTX 4090 | 30 s clip, 32-bit | Multimodal.cpp<br>audio.cpp<br>ONNX Runtime<br>PyTorch | **23.1 ms**<br>107 ms<br>45.4 ms<br>28.6 ms | –<br>–<br>–<br>– | – | – | – |
| NVIDIA RTX 4090 | 16-bit | Multimodal.cpp<br>PyTorch | **12.3 ms**<br>21.8 ms | –<br>– | **553 MiB**<br>1.15 GiB | **3187**<br>245 | **0.5 s**<br>8.8 s |
| NVIDIA RTX 4090 | 30 s clip, 16-bit | Multimodal.cpp<br>PyTorch | **22.1 ms**<br>57.9 ms | –<br>– | – | – | – |
| AMD Radeon RX 7900 XTX | 32-bit | Multimodal.cpp<br>audio.cpp<br>PyTorch | 9.7 ms<br>63.7 ms<br>**9.0 ms** | –<br>–<br>– | **405 MiB**<br>640 MiB<br>475 MiB | **2012**<br>375<br>27 | **0.5 s**<br>0.5 s<br>6.0 s |
| AMD Radeon RX 7900 XTX | 16-bit | Multimodal.cpp<br>PyTorch | **10.1 ms**<br>10.8 ms | –<br>– | **392 MiB**<br>473 MiB | **1951**<br>27 | **0.5 s**<br>6.0 s |
| AMD Radeon RX 7900 XTX | 30 s clip, 32-bit | Multimodal.cpp<br>audio.cpp<br>PyTorch | 19.2 ms<br>105 ms<br>**14.4 ms** | –<br>–<br>– | – | – | – |
| AMD Radeon RX 7900 XTX | 30 s clip, 16-bit | Multimodal.cpp<br>PyTorch | **18.9 ms**<br>20.5 ms | –<br>– | – | – | – |
| Galaxy S25 | 32-bit | Multimodal.cpp<br>audio.cpp | **206 ms**<br>1.04 s | –<br>– | **157 MiB**<br>329 MiB | **60**<br>9 | **0.6 s**<br>0.8 s |
| iPhone 17 Pro | 32-bit | Multimodal.cpp<br>audio.cpp<br>ONNX Runtime | **102 ms**<br>425 ms<br>988 ms | –<br>–<br>– | **82 MiB**<br>112 MiB<br>383 MiB | – | **1.7 s**<br>1.8 s<br>– |
| Apple M6 Mac CPU | 32-bit | Multimodal.cpp<br>audio.cpp<br>PyTorch | **73.0 ms**<br>505 ms<br>136 ms | –<br>–<br>– | **203 MiB**<br>614 MiB<br>2.42 GiB | – | **0.1 s**<br>0.2 s<br>2.9 s |
| Apple M6 Mac GPU | 32-bit | Multimodal.cpp<br>audio.cpp<br>PyTorch | **24.6 ms**<br>156 ms<br>59.9 ms | –<br>–<br>– | **89 MiB**<br>139 MiB<br>3.45 GiB | – | **0.1 s**<br>0.2 s<br>3.0 s |
