# Moonshine Streaming Medium benchmarks

[All benchmarks](../benchmarks.md) · [How we measured](../benchmarks.md#how-we-measured) · [Run this model](../models/moonshine.md)

![Results of Moonshine Streaming Medium on each device](moonshine-streaming-medium.png)

## All results

| Device | Setup | Engine | Time to finish | Peak memory | Real-time users | Cold start |
|---|---|---|---|---|---|---|
| EPYC 9654 CPU | 32-bit | Multimodal.cpp<br>audio.cpp<br>PyTorch | **1.03 s**<br>1.71 s<br>3.48 s | **1.28 GiB**<br>1.46 GiB<br>1.44 GiB | **20**<br>8<br>4 | **0.8 s**<br>2.3 s<br>6.6 s |
| EPYC 9654 CPU | 16-bit, F16 | Multimodal.cpp<br>audio.cpp<br>PyTorch | **776 ms**<br>2.24 s<br>15.2 s | **811 MiB**<br>962 MiB<br>1.78 GiB | **20**<br>7<br>0 | **0.6 s**<br>3.0 s<br>11.7 s |
| EPYC 9654 CPU | 16-bit, BF16 | Multimodal.cpp<br>PyTorch | **831 ms**<br>1.81 s | **839 MiB**<br>1.78 GiB | **17**<br>6 | **0.9 s**<br>5.8 s |
| EPYC 9654 CPU | 8-bit | Multimodal.cpp<br>audio.cpp<br>Original ONNX app | **973 ms**<br>1.14 s<br>3.41 s | **608 MiB**<br>751 MiB<br>1.18 GiB | 13<br>5<br>**27** | **1.4 s**<br>1.8 s<br>3.9 s |
| NVIDIA RTX 4090 | 32-bit | Multimodal.cpp<br>audio.cpp<br>PyTorch | **105 ms**<br>163 ms<br>879 ms | **1.55 GiB**<br>1.71 GiB<br>1.70 GiB | **470**<br>99<br>88 | **0.7 s**<br>1.4 s<br>7.7 s |
| NVIDIA RTX 4090 | 16-bit, F16 | Multimodal.cpp<br>audio.cpp<br>PyTorch | **88.5 ms**<br>144 ms<br>921 ms | **1.11 GiB**<br>1.18 GiB<br>1.17 GiB | **559**<br>134<br>208 | **0.6 s**<br>2.0 s<br>5.7 s |
| NVIDIA RTX 4090 | 16-bit, BF16 | Multimodal.cpp<br>PyTorch | **89.2 ms**<br>899 ms | **1.13 GiB**<br>1.17 GiB | **535**<br>123 | **0.6 s**<br>7.3 s |
| NVIDIA RTX 4090 | 8-bit | Multimodal.cpp<br>audio.cpp | **87.1 ms**<br>143 ms | **931 MiB**<br>1,015 MiB | **527**<br>131 | **0.5 s**<br>0.7 s |
| AMD Radeon RX 7900 XTX | 32-bit | Multimodal.cpp<br>audio.cpp<br>PyTorch | **180 ms**<br>237 ms<br>545 ms | **1.42 GiB**<br>1.56 GiB<br>1.62 GiB | **157**<br>46<br>8 | **1.2 s**<br>2.3 s<br>10.5 s |
| AMD Radeon RX 7900 XTX | 16-bit, F16 | Multimodal.cpp<br>audio.cpp<br>PyTorch | **162 ms**<br>215 ms<br>460 ms | **987 MiB**<br>1.03 GiB<br>1.37 GiB | **211**<br>46<br>7 | **1.0 s**<br>2.6 s<br>8.8 s |
| AMD Radeon RX 7900 XTX | 16-bit, BF16 | Multimodal.cpp<br>PyTorch | **160 ms**<br>454 ms | **1.04 GiB**<br>1.38 GiB | **207**<br>9 | **1.2 s**<br>9.0 s |
| AMD Radeon RX 7900 XTX | 8-bit | Multimodal.cpp<br>audio.cpp | **175 ms**<br>250 ms | **819 MiB**<br>848 MiB | **212**<br>43 | **1.0 s**<br>1.3 s |
| Galaxy S25 | 32-bit | Multimodal.cpp<br>audio.cpp | **2.16 s**<br>2.89 s | **1.21 GiB**<br>1.33 GiB | **6**<br>3 | **1.8 s**<br>2.6 s |
| iPhone 17 Pro | 32-bit | Multimodal.cpp<br>audio.cpp | **781 ms**<br>875 ms | **1.13 GiB**<br>1.24 GiB | – | **2.6 s**<br>2.6 s |
| iPhone 17 Pro | 16-bit, F16 | Multimodal.cpp<br>audio.cpp | **512 ms**<br>593 ms | **690 MiB**<br>1.03 GiB | – | **2.4 s**<br>2.5 s |
| iPhone 17 Pro | 8-bit | Multimodal.cpp<br>audio.cpp<br>Original ONNX app | **394 ms**<br>469 ms<br>2.91 s | **485 MiB**<br>583 MiB<br>863 MiB | – | 1.7 s<br>1.7 s<br>– |
| Apple M6 Mac CPU | 32-bit, footprint / resident | Multimodal.cpp<br>audio.cpp<br>PyTorch | **433 ms**<br>560 ms<br>610 ms | **288 MiB / 1.27 GiB**<br>1.59 / 2.61 GiB<br>719 MiB / 1.69 GiB | – | **0.8 s**<br>1.2 s<br>4.7 s |
| Apple M6 Mac GPU | 32-bit, footprint / with model files | Multimodal.cpp<br>audio.cpp<br>PyTorch | **336 ms**<br>385 ms<br>403 ms | **1.17 / 2.09 GiB**<br>1.37 / 2.33 GiB<br>2.48 / 2.48 GiB | – | **0.7 s**<br>2.0 s<br>4.8 s |
