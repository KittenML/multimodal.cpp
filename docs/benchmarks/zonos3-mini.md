# ZONOS3-Mini benchmarks

[All benchmarks](../benchmarks.md) · [How we measured](../benchmarks.md#how-we-measured) · [Run this model](../models/zonos3.md)

![Results of ZONOS3-Mini on each device](zonos3-mini.png)

## All results

| Device | Setup | Engine | Time to finish | RTF | Peak memory | Real-time users | Cold start |
|---|---|---|---|---|---|---|---|
| EPYC 7763 CPU | 32-bit | Multimodal.cpp<br>audio.cpp<br>Zyphra GGML<br>PyTorch | 2.46 s<br>**2.25 s**<br>3.23 s<br>6.17 s | 0.36<br>0.34<br>0.48<br>0.84 | **3.75 GiB**<br>4.28 GiB<br>4.84 GiB<br>11.5 GiB | 2<br>2<br>**4**<br>0 | **1.5 s**<br>5.8 s<br>8.0 s<br>27.0 s |
| EPYC 7763 CPU | 16-bit, BF16 | Multimodal.cpp<br>PyTorch | **1.91 s**<br>23.7 s | 0.27<br>3.1 | **2.11 GiB**<br>9.79 GiB | **2**<br>0 | **1.0 s**<br>36.5 s |
| EPYC 7763 CPU | 16-bit, F16 | Multimodal.cpp<br>audio.cpp<br>Zyphra GGML | 1.78 s<br>**1.70 s**<br>2.60 s | 0.27<br>0.27<br>0.37 | **2.10 GiB**<br>2.63 GiB<br>3.20 GiB | 2<br>2<br>**5** | **1.1 s**<br>3.7 s<br>6.2 s |
| EPYC 7763 CPU | 8-bit | Multimodal.cpp<br>audio.cpp<br>Zyphra GGML | **1.66 s**<br>1.72 s<br>2.22 s | 0.26<br>0.24<br>0.32 | **1.41 GiB**<br>1.92 GiB<br>2.48 GiB | 2<br>3<br>**6** | **1.0 s**<br>3.1 s<br>5.7 s |
| EPYC 7763 CPU | 4-bit | Multimodal.cpp<br>audio.cpp<br>Zyphra GGML | **1.73 s**<br>1.81 s<br>2.01 s | 0.24<br>0.25<br>0.30 | **1.07 GiB**<br>1.60 GiB<br>2.12 GiB | 2<br>3<br>**7** | **1.0 s**<br>2.9 s<br>5.5 s |
| NVIDIA RTX 4090 | 32-bit | Multimodal.cpp<br>audio.cpp<br>Zyphra GGML | **361 ms**<br>463 ms<br>626 ms | 0.055<br>0.072<br>0.088 | **4.15 GiB**<br>4.40 GiB<br>5.18 GiB | 52<br>6<br>**56** | **1.6 s**<br>1.7 s<br>2.4 s |
| NVIDIA RTX 4090 | 16-bit, BF16 | Multimodal.cpp<br>PyTorch | 328 ms<br>321 ms | 0.049<br>0.047 | **2.50 GiB**<br>21.3 GiB | 46<br>**84** | **1.4 s**<br>55.3 s |
| NVIDIA RTX 4090 | 16-bit, F16 | Multimodal.cpp<br>audio.cpp<br>Zyphra GGML<br>PyTorch | **338 ms**<br>452 ms<br>824 ms<br>350 ms | 0.051<br>0.070<br>0.12<br>0.051 | **2.50 GiB**<br>2.75 GiB<br>3.57 GiB<br>21.3 GiB | 38<br>6<br>52<br>**92** | 1.4 s<br>1.4 s<br>1.9 s<br>56.2 s |
| NVIDIA RTX 4090 | 8-bit | Multimodal.cpp<br>audio.cpp<br>Zyphra GGML | 331 ms<br>**323 ms**<br>589 ms | 0.051<br>0.049<br>0.086 | **1.81 GiB**<br>2.05 GiB<br>2.74 GiB | 48<br>10<br>**64** | **1.3 s**<br>1.5 s<br>1.9 s |
| NVIDIA RTX 4090 | 4-bit | Multimodal.cpp<br>audio.cpp<br>Zyphra GGML | 325 ms<br>322 ms<br>593 ms | –<br>0.047<br>0.097 | **1.47 GiB**<br>1.69 GiB<br>2.38 GiB | 40<br>11<br>**68** | **1.3 s**<br>1.4 s<br>1.9 s |
| NVIDIA RTX 3060 | 32-bit | Multimodal.cpp<br>audio.cpp<br>Zyphra GGML | **482 ms**<br>552 ms<br>744 ms | 0.070<br>0.081<br>0.11 | **3.85 GiB**<br>4.09 GiB<br>4.87 GiB | **42**<br>6<br>16 | 1.1 s<br>**1.0 s**<br>1.8 s |
| NVIDIA RTX 3060 | 16-bit, BF16 | Multimodal.cpp<br>PyTorch | 439 ms<br>**404 ms** | 0.065<br>0.059 | **2.20 GiB**<br>11.2 GiB | **42**<br>2 | **1.1 s**<br>65.9 s |
| NVIDIA RTX 3060 | 16-bit, F16 | Multimodal.cpp<br>audio.cpp<br>Zyphra GGML<br>PyTorch | 450 ms<br>503 ms<br>808 ms<br>**402 ms** | 0.065<br>0.072<br>0.12<br>0.059 | **2.20 GiB**<br>2.45 GiB<br>3.25 GiB<br>11.2 GiB | **42**<br>7<br>16<br>2 | 1.0 s<br>**0.8 s**<br>1.6 s<br>66.3 s |
| NVIDIA RTX 3060 | 8-bit | Multimodal.cpp<br>audio.cpp<br>Zyphra GGML | 406 ms<br>402 ms<br>644 ms | 0.060<br>0.058<br>0.095 | **1.50 GiB**<br>1.74 GiB<br>2.47 GiB | **42**<br>9<br>24 | 0.9 s<br>0.9 s<br>1.6 s |
| NVIDIA RTX 3060 | 4-bit | Multimodal.cpp<br>audio.cpp<br>Zyphra GGML | 413 ms<br>**395 ms**<br>652 ms | 0.060<br>0.057<br>0.093 | **1.17 GiB**<br>1.39 GiB<br>2.09 GiB | **42**<br>9<br>24 | 0.9 s<br>0.9 s<br>1.5 s |
| AMD Radeon RX 7900 XTX | 32-bit | Multimodal.cpp<br>audio.cpp<br>Zyphra GGML | **828 ms**<br>872 ms<br>1.34 s | 0.12<br>0.13<br>0.20 | **3.98 GiB**<br>4.29 GiB<br>5.30 GiB | 9<br>4<br>**13** | **2.5 s**<br>5.1 s<br>4.5 s |
| AMD Radeon RX 7900 XTX | 16-bit, BF16 | Multimodal.cpp | 818 ms | 0.12 | 2.35 GiB | 18 | 2.3 s |
| AMD Radeon RX 7900 XTX | 16-bit, F16 | Multimodal.cpp<br>audio.cpp<br>Zyphra GGML | **829 ms**<br>852 ms<br>1.46 s | 0.12<br>0.12<br>0.20 | **2.34 GiB**<br>2.65 GiB<br>3.70 GiB | **18**<br>4<br>12 | **2.2 s**<br>3.4 s<br>3.5 s |
| AMD Radeon RX 7900 XTX | 8-bit | Multimodal.cpp<br>audio.cpp<br>Zyphra GGML | **831 ms**<br>856 ms<br>1.49 s | 0.13<br>0.12<br>0.20 | **1.67 GiB**<br>1.95 GiB<br>2.87 GiB | 17<br>4<br>**24** | **2.1 s**<br>2.6 s<br>3.2 s |
| AMD Radeon RX 7900 XTX | 4-bit | Multimodal.cpp<br>audio.cpp<br>Zyphra GGML | 871 ms<br>**842 ms**<br>1.42 s | 0.12<br>0.12<br>0.20 | **1.33 GiB**<br>1.60 GiB<br>2.50 GiB | 18<br>4<br>**24** | **2.1 s**<br>2.5 s<br>3.2 s |
| GB10 Arm CPU, 10 cores | 32-bit | Multimodal.cpp<br>audio.cpp<br>Zyphra GGML | 4.80 s<br>**3.64 s**<br>5.92 s | 0.62<br>0.53<br>0.83 | **3.75 GiB**<br>4.30 GiB<br>4.82 GiB | 1<br>1<br>1 | **1.9 s**<br>3.1 s<br>16.5 s |
| GB10 Arm CPU, 10 cores | 16-bit, BF16 | Multimodal.cpp | 3.62 s | 0.48 | 2.10 GiB | 1 | 1.7 s |
| GB10 Arm CPU, 10 cores | 16-bit, F16 | Multimodal.cpp<br>audio.cpp<br>Zyphra GGML | **3.36 s**<br>4.35 s<br>5.15 s | 0.48<br>0.62<br>0.75 | **2.10 GiB**<br>2.64 GiB<br>3.17 GiB | 1<br>1<br>0 | **1.6 s**<br>2.4 s<br>15.9 s |
| GB10 Arm CPU, 10 cores | 8-bit | Multimodal.cpp<br>audio.cpp<br>Zyphra GGML | 3.53 s<br>**2.84 s**<br>4.71 s | 0.49<br>0.59<br>0.70 | **1.41 GiB**<br>1.91 GiB<br>2.46 GiB | 1<br>1<br>1 | **1.6 s**<br>2.0 s<br>14.7 s |
| GB10 Arm CPU, 10 cores | 4-bit | Multimodal.cpp<br>audio.cpp<br>Zyphra GGML | **3.00 s**<br>3.13 s<br>5.02 s | 0.45<br>0.60<br>0.70 | **1.08 GiB**<br>1.58 GiB<br>2.10 GiB | 0<br>1<br>1 | **1.4 s**<br>2.1 s<br>14.7 s |
| Apple M6 Mac CPU | 16-bit, F16, footprint / resident | Multimodal.cpp<br>audio.cpp<br>Zyphra GGML | 903 ms<br>1.33 s<br>**578 ms** | 0.13<br>0.19<br>0.085 | **0.13 / 1.90 GiB**<br>2.64 / 3.37 GiB<br>3.36 / 3.40 GiB | 4<br>3<br>**8+** | **0.5 s**<br>0.9 s<br>1.5 s |
| Apple M6 Mac CPU | 8-bit, footprint / resident | Multimodal.cpp<br>audio.cpp<br>Zyphra GGML | 869 ms<br>1.21 s<br>**496 ms** | 0.12<br>0.17<br>0.072 | **0.13 / 1.28 GiB**<br>2.16 / 2.41 GiB<br>2.80 / 2.84 GiB | 4<br>3<br>**8+** | **0.4 s**<br>1.0 s<br>1.6 s |
| Apple M6 Mac CPU | 4-bit, footprint / resident | Multimodal.cpp<br>audio.cpp<br>Zyphra GGML | 876 ms<br>1.21 s<br>**480 ms** | 0.12<br>0.17<br>0.070 | **0.13 / 0.97 GiB**<br>1.80 / 2.05 GiB<br>2.45 / 2.48 GiB | 3<br>1<br>**8+** | **0.5 s**<br>0.9 s<br>1.4 s |
| Apple M6 Mac GPU | 16-bit, F16, footprint / with model files | Multimodal.cpp<br>audio.cpp<br>Zyphra GGML | 474 ms<br>449 ms<br>452 ms | 0.074<br>0.065<br>0.066 | **0.13 / 2.07 GiB**<br>2.25 / 2.25 GiB<br>2.76 / 2.76 GiB | 7<br>8+<br>8+ | **0.3 s**<br>0.6 s<br>0.8 s |
| Apple M6 Mac GPU | 8-bit, footprint / with model files | Multimodal.cpp<br>audio.cpp<br>Zyphra GGML | 446 ms<br>**380 ms**<br>390 ms | 0.069<br>0.056<br>0.057 | **0.13 / 1.38 GiB**<br>1.77 / 1.77 GiB<br>2.21 / 2.21 GiB | – | **0.3 s**<br>0.5 s<br>0.7 s |
| Apple M6 Mac GPU | 4-bit, footprint / with model files | Multimodal.cpp<br>audio.cpp<br>Zyphra GGML | 446 ms<br>**353 ms**<br>370 ms | 0.063<br>0.052<br>0.053 | **0.13 / 1.04 GiB**<br>1.42 / 1.42 GiB<br>1.84 / 1.84 GiB | – | **0.3 s**<br>0.4 s<br>0.6 s |

## Streaming

Paragraphs of text with `stream` on: the time until the first audio arrives, and until the last.

| Device | Setup | Engine | First audio | Time to finish | RTF | Peak memory |
|---|---|---|---|---|---|---|
| EPYC 7763 CPU | 32-bit | Multimodal.cpp<br>audio.cpp<br>Zyphra GGML<br>PyTorch | **206 ms**<br>619 ms<br>477 ms<br>1.61 s | 9.95 s<br>9.27 s<br>**7.18 s**<br>22.4 s | 0.36<br>0.37<br>0.28<br>0.81 | **3.79 GiB**<br>4.25 GiB<br>4.84 GiB<br>11.4 GiB |
| EPYC 7763 CPU | 16-bit, BF16 | Multimodal.cpp<br>PyTorch | **217 ms**<br>2.53 s | **8.15 s**<br>70.2 s | 0.26<br>2.6 | **2.13 GiB**<br>9.79 GiB |
| EPYC 7763 CPU | 16-bit, F16 | Multimodal.cpp<br>audio.cpp<br>Zyphra GGML | **176 ms**<br>534 ms<br>358 ms | 6.92 s<br>7.04 s<br>**5.59 s** | 0.25<br>0.28<br>0.20 | **2.14 GiB**<br>2.61 GiB<br>3.19 GiB |
| EPYC 7763 CPU | 8-bit | Multimodal.cpp<br>audio.cpp<br>Zyphra GGML | **168 ms**<br>507 ms<br>330 ms | 5.60 s<br>6.98 s<br>**4.80 s** | 0.21<br>0.25<br>0.18 | **1.45 GiB**<br>1.90 GiB<br>2.47 GiB |
| EPYC 7763 CPU | 4-bit | Multimodal.cpp<br>audio.cpp<br>Zyphra GGML | **171 ms**<br>509 ms<br>351 ms | 5.68 s<br>6.37 s<br>**5.02 s** | 0.22<br>0.24<br>0.19 | **1.11 GiB**<br>1.49 GiB<br>2.12 GiB |
| NVIDIA RTX 4090 | 32-bit | Multimodal.cpp<br>audio.cpp<br>Zyphra GGML | **49.8 ms**<br>271 ms<br>97.1 ms | **1.21 s**<br>1.68 s<br>1.27 s | 0.045<br>0.067<br>0.048 | **4.16 GiB**<br>4.33 GiB<br>5.00 GiB |
| NVIDIA RTX 4090 | 16-bit, BF16 | Multimodal.cpp<br>PyTorch | 51.8 ms<br>**46.2 ms** | 1.11 s<br>**1.05 s** | 0.041<br>0.040 | **2.52 GiB**<br>21.2 GiB |
| NVIDIA RTX 4090 | 16-bit, F16 | Multimodal.cpp<br>audio.cpp<br>Zyphra GGML<br>PyTorch | 47.3 ms<br>261 ms<br>109 ms<br>47.1 ms | 1.13 s<br>2.04 s<br>1.78 s<br>1.11 s | 0.042<br>0.073<br>0.067<br>0.041 | **2.51 GiB**<br>2.68 GiB<br>3.40 GiB<br>21.2 GiB |
| NVIDIA RTX 4090 | 8-bit | Multimodal.cpp<br>audio.cpp<br>Zyphra GGML | **48.3 ms**<br>258 ms<br>91.6 ms | **1.07 s**<br>1.21 s<br>1.30 s | 0.040<br>0.046<br>0.046 | **1.82 GiB**<br>1.98 GiB<br>2.54 GiB |
| NVIDIA RTX 4090 | 4-bit | Multimodal.cpp<br>audio.cpp<br>Zyphra GGML | **48.5 ms**<br>249 ms<br>94.9 ms | **1.06 s**<br>1.20 s<br>1.23 s | 0.040<br>0.045<br>0.046 | **1.48 GiB**<br>1.63 GiB<br>2.18 GiB |
| NVIDIA RTX 3060 | 32-bit | Multimodal.cpp<br>audio.cpp<br>Zyphra GGML | **66.7 ms**<br>262 ms<br>98.2 ms | 1.67 s<br>2.12 s<br>1.69 s | 0.061<br>0.077<br>0.062 | **3.86 GiB**<br>4.03 GiB<br>4.70 GiB |
| NVIDIA RTX 3060 | 16-bit, BF16 | Multimodal.cpp<br>PyTorch | 82.1 ms<br>**50.9 ms** | **1.50 s**<br>1.65 s | 0.056<br>0.061 | **2.21 GiB**<br>11.1 GiB |
| NVIDIA RTX 3060 | 16-bit, F16 | Multimodal.cpp<br>audio.cpp<br>Zyphra GGML<br>PyTorch | **46.2 ms**<br>255 ms<br>104 ms<br>51.0 ms | **1.55 s**<br>1.88 s<br>1.78 s<br>1.66 s | 0.057<br>0.069<br>0.066<br>0.060 | **2.21 GiB**<br>2.37 GiB<br>3.09 GiB<br>11.1 GiB |
| NVIDIA RTX 3060 | 8-bit | Multimodal.cpp<br>audio.cpp<br>Zyphra GGML | **46.5 ms**<br>266 ms<br>90.1 ms | **1.41 s**<br>1.54 s<br>1.61 s | 0.052<br>0.056<br>0.058 | **1.52 GiB**<br>1.67 GiB<br>2.25 GiB |
| NVIDIA RTX 3060 | 4-bit | Multimodal.cpp<br>audio.cpp<br>Zyphra GGML | **46.3 ms**<br>254 ms<br>89.6 ms | **1.43 s**<br>1.50 s<br>1.56 s | 0.052<br>0.055<br>0.058 | **1.18 GiB**<br>1.32 GiB<br>1.87 GiB |
| AMD Radeon RX 7900 XTX | 32-bit | Multimodal.cpp<br>audio.cpp<br>Zyphra GGML | **101 ms**<br>354 ms<br>183 ms | 2.86 s<br>3.47 s<br>**2.76 s** | 0.11<br>0.13<br>0.10 | **4.00 GiB**<br>4.26 GiB<br>5.10 GiB |
| AMD Radeon RX 7900 XTX | 16-bit, BF16 | Multimodal.cpp | 77.1 ms | 2.81 s | 0.10 | 2.44 GiB |
| AMD Radeon RX 7900 XTX | 16-bit, F16 | Multimodal.cpp<br>audio.cpp<br>Zyphra GGML | **76.3 ms**<br>333 ms<br>186 ms | 2.82 s<br>3.48 s<br>**2.72 s** | 0.10<br>0.13<br>0.10 | **2.43 GiB**<br>2.61 GiB<br>3.51 GiB |
| AMD Radeon RX 7900 XTX | 8-bit | Multimodal.cpp<br>audio.cpp<br>Zyphra GGML | **74.4 ms**<br>334 ms<br>169 ms | 2.85 s<br>3.45 s<br>**2.67 s** | 0.11<br>0.13<br>0.10 | **1.76 GiB**<br>1.91 GiB<br>2.65 GiB |
| AMD Radeon RX 7900 XTX | 4-bit | Multimodal.cpp<br>audio.cpp<br>Zyphra GGML | **75.2 ms**<br>359 ms<br>157 ms | 2.85 s<br>3.51 s<br>**2.69 s** | 0.11<br>0.13<br>0.10 | **1.42 GiB**<br>1.56 GiB<br>2.28 GiB |
| GB10 Arm CPU, 10 cores | 32-bit | Multimodal.cpp<br>audio.cpp<br>Zyphra GGML | **422 ms**<br>856 ms<br>1.18 s | 14.9 s<br>15.0 s<br>26.1 s | 0.56<br>0.57<br>0.95 | **3.79 GiB**<br>4.26 GiB<br>4.82 GiB |
| GB10 Arm CPU, 10 cores | 16-bit, BF16 | Multimodal.cpp | 307 ms | 11.9 s | 0.43 | 2.14 GiB |
| GB10 Arm CPU, 10 cores | 16-bit, F16 | Multimodal.cpp<br>audio.cpp<br>Zyphra GGML | **472 ms**<br>763 ms<br>1.21 s | **12.5 s**<br>13.6 s<br>24.1 s | 0.46<br>0.51<br>0.89 | **2.14 GiB**<br>2.62 GiB<br>3.17 GiB |
| GB10 Arm CPU, 10 cores | 8-bit | Multimodal.cpp<br>audio.cpp<br>Zyphra GGML | **365 ms**<br>682 ms<br>960 ms | 11.7 s<br>**11.1 s**<br>22.0 s | 0.43<br>0.43<br>0.81 | **1.45 GiB**<br>1.91 GiB<br>2.46 GiB |
| GB10 Arm CPU, 10 cores | 4-bit | Multimodal.cpp<br>audio.cpp<br>Zyphra GGML | **437 ms**<br>663 ms<br>1.05 s | 12.2 s<br>**10.7 s**<br>22.7 s | 0.44<br>0.42<br>0.81 | **1.11 GiB**<br>1.58 GiB<br>2.10 GiB |
| Apple M6 Mac CPU | 16-bit, F16, footprint / resident | Multimodal.cpp<br>audio.cpp<br>Zyphra GGML | **96.2 ms**<br>342 ms<br>178 ms | 3.41 s<br>5.20 s<br>**2.09 s** | 0.12<br>0.18<br>0.075 | **0.14 / 1.94 GiB**<br>2.59 / 3.37 GiB<br>3.39 / 3.40 GiB |
| Apple M6 Mac CPU | 8-bit, footprint / resident | Multimodal.cpp<br>audio.cpp<br>Zyphra GGML | **82.6 ms**<br>342 ms<br>141 ms | 3.24 s<br>4.87 s<br>**1.90 s** | 0.12<br>0.18<br>0.069 | **0.14 / 1.30 GiB**<br>2.12 / 2.41 GiB<br>2.81 / 2.85 GiB |
| Apple M6 Mac CPU | 4-bit, footprint / resident | Multimodal.cpp<br>audio.cpp<br>Zyphra GGML | **86.3 ms**<br>357 ms<br>139 ms | 3.21 s<br>5.19 s<br>**1.87 s** | 0.12<br>0.18<br>0.068 | **0.14 / 0.98 GiB**<br>1.75 / 2.05 GiB<br>2.45 / 2.49 GiB |
| Apple M6 Mac GPU | 16-bit, F16, footprint / with model files | Multimodal.cpp<br>audio.cpp<br>Zyphra GGML | **50.3 ms**<br>258 ms<br>76.4 ms | 1.65 s<br>1.68 s<br>**1.37 s** | 0.061<br>0.063<br>0.052 | **0.13 / 2.07 GiB**<br>2.24 / 2.24 GiB<br>2.70 / 2.70 GiB |
| Apple M6 Mac GPU | 8-bit, footprint / with model files | Multimodal.cpp<br>audio.cpp<br>Zyphra GGML | **47.8 ms**<br>252 ms<br>73.0 ms | 1.52 s<br>1.46 s<br>**1.22 s** | 0.056<br>0.054<br>0.044 | **0.13 / 1.38 GiB**<br>1.76 / 1.76 GiB<br>2.14 / 2.14 GiB |
| Apple M6 Mac GPU | 4-bit, footprint / with model files | Multimodal.cpp<br>audio.cpp<br>Zyphra GGML | **47.1 ms**<br>275 ms<br>71.6 ms | 1.47 s<br>1.39 s<br>**1.11 s** | 0.054<br>0.051<br>0.041 | **0.13 / 1.04 GiB**<br>1.40 / 1.40 GiB<br>1.78 / 1.78 GiB |
