# Ideogram 4.6 dev benchmarks

[All benchmarks](../benchmarks.md) · [How we measured](../benchmarks.md#how-we-measured) · [Run this model](../models/ideogram.md)

![Results of Ideogram 4.6 dev on each device, for every engine](ideogram-4-6-dev.png)

## All results

| Device | Setup | Engine | Time to finish | Peak memory | Real-time users | Cold start |
|---|---|---|---|---|---|---|
| EPYC 7742 CPU, 16 cores | 256x256, 16-bit | Multimodal.cpp<br>stable-⁠diffusion.cpp<br>PyTorch | **50.3 s**<br>130 s<br>2574 s | **30.9 GiB**<br>34.6 GiB<br>57.1 GiB | **0**<br>**0**<br>**0** | **93.3 s**<br>150 s<br>2894 s |
| EPYC 7742 CPU, 16 cores | 256x256, 8-bit FP8 | Multimodal.cpp<br>stable-⁠diffusion.cpp<br>PyTorch | **110 s**<br>131 s<br>2705 s | **23.0 GiB**<br>34.6 GiB<br>35.8 GiB | **0**<br>**0**<br>**0** | **115 s**<br>147 s<br>3058 s |
| EPYC 7742 CPU, 16 cores | 256x256, 8-bit Q8_0 | Multimodal.cpp<br>stable-⁠diffusion.cpp<br>PyTorch | **54.8 s**<br>128 s<br>– | **23.0 GiB**<br>24.4 GiB<br>– | **0**<br>**0**<br>– | **68.7 s**<br>131 s<br>– |
| EPYC 7742 CPU, 16 cores | 256x256, 4-bit | Multimodal.cpp<br>stable-⁠diffusion.cpp<br>PyTorch | **60.0 s**<br>71.0 s<br>NOT RUN: `bnb 4-bit weights require a CUDA device, got device=cpu` | **18.9 GiB**<br>20.4 GiB<br>– | **0**<br>**0**<br>– | 70.0 s<br>**67.8 s**<br>– |
| GB10 Arm CPU, 20 cores | 256x256, 16-bit | Multimodal.cpp<br>stable-⁠diffusion.cpp<br>PyTorch | **34.4 s**<br>150 s<br>94.3 s | **30.7 GiB**<br>34.9 GiB<br>56.4 GiB | **0**<br>**0**<br>**0** | **75.1 s**<br>152 s<br>135 s |
| GB10 Arm CPU, 20 cores | 256x256, 8-bit FP8 | Multimodal.cpp<br>stable-⁠diffusion.cpp<br>PyTorch | 155 s<br>155 s<br>**112 s** | **22.9 GiB**<br>32.9 GiB<br>35.8 GiB | **0**<br>**0**<br>**0** | **172 s**<br>174 s<br>254 s |
| GB10 Arm CPU, 20 cores | 256x256, 8-bit Q8_0 | Multimodal.cpp<br>stable-⁠diffusion.cpp<br>PyTorch | **39.5 s**<br>110 s<br>– | **22.9 GiB**<br>24.5 GiB<br>– | **0**<br>**0**<br>– | **61.6 s**<br>120 s<br>– |
| GB10 Arm CPU, 20 cores | 256x256, 4-bit | Multimodal.cpp<br>stable-⁠diffusion.cpp<br>PyTorch | **41.2 s**<br>105 s<br>NOT RUN: `bnb 4-bit weights require a CUDA device, got device=cpu` | **18.7 GiB**<br>20.4 GiB<br>– | **0**<br>**0**<br>– | **53.2 s**<br>113 s<br>– |
| Galaxy S25 | 256x256, 4-bit | Multimodal.cpp<br>stable-⁠diffusion.cpp | 334 s<br>– | 5.60 GiB<br>– | 0<br>– | 334 s<br>– |
| Apple M6 Mac CPU | 256x256, 4-bit | Multimodal.cpp<br>stable-⁠diffusion.cpp | **166 s**<br>385 s | 11.6 GiB<br>**10.3 GiB** | **0**<br>**0** | **168 s**<br>404 s |
| Apple M6 Mac GPU | 512x512, 8-bit Q8_0 | Multimodal.cpp<br>stable-⁠diffusion.cpp | **39.2 s**<br>44.3 s | **12.0 GiB**<br>14.9 GiB | **0**<br>**0** | **58.0 s**<br>71.9 s |
| Apple M6 Mac GPU | 512x512, 4-bit | Multimodal.cpp<br>stable-⁠diffusion.cpp | **26.8 s**<br>31.4 s | **10.6 GiB**<br>11.0 GiB | **1**<br>0 | **45.8 s**<br>52.8 s |
| Apple M6 Mac GPU | 1024x1024, 4-bit | Multimodal.cpp<br>stable-⁠diffusion.cpp | **137 s**<br>175 s | 11.4 GiB<br>**11.1 GiB** | **0**<br>**0** | **147 s**<br>179 s |
| NVIDIA RTX 3060 | 512x512, 16-bit | Multimodal.cpp<br>stable-⁠diffusion.cpp<br>PyTorch | NOT RUN: out of GPU memory<br>16.1 s<br>NOT RUN: out of GPU memory | –<br>11.2 GiB<br>– | –<br>1<br>– | –<br>54.2 s<br>– |
| NVIDIA RTX 3060 | 1024x1024, 16-bit | Multimodal.cpp<br>stable-⁠diffusion.cpp<br>PyTorch | NOT RUN: out of GPU memory<br>32.3 s<br>NOT RUN: out of GPU memory | –<br>11.3 GiB<br>– | –<br>0<br>– | –<br>66.1 s<br>– |
| NVIDIA RTX 3060 | 512x512, 8-bit FP8 | Multimodal.cpp<br>stable-⁠diffusion.cpp<br>PyTorch | **11.0 s**<br>12.1 s<br>24.7 s | **9.51 GiB**<br>11.3 GiB<br>10.6 GiB | **2**<br>**2**<br>1 | **22.2 s**<br>33.7 s<br>503 s |
| NVIDIA RTX 3060 | 1024x1024, 8-bit FP8 | Multimodal.cpp<br>stable-⁠diffusion.cpp<br>PyTorch | 43.3 s<br>**35.0 s**<br>NOT RUN: out of GPU memory | **10.7 GiB**<br>11.4 GiB<br>– | **0**<br>**0**<br>– | **53.4 s**<br>57.6 s<br>– |
| NVIDIA RTX 3060 | 512x512, 8-bit Q8_0 | Multimodal.cpp<br>stable-⁠diffusion.cpp<br>PyTorch | **10.1 s**<br>11.0 s<br>– | **10.2 GiB**<br>11.2 GiB<br>– | **2**<br>**2**<br>– | **13.4 s**<br>32.0 s<br>– |
| NVIDIA RTX 3060 | 1024x1024, 8-bit Q8_0 | Multimodal.cpp<br>stable-⁠diffusion.cpp<br>PyTorch | NOT RUN: out of GPU memory<br>34.5 s<br>– | –<br>11.2 GiB<br>– | –<br>0<br>– | –<br>55.2 s<br>– |
| NVIDIA RTX 3060 | 512x512, 4-bit | Multimodal.cpp<br>stable-⁠diffusion.cpp<br>PyTorch | **10.5 s**<br>10.7 s<br>NOT RUN: out of GPU memory | **6.00 GiB**<br>11.1 GiB<br>– | **2**<br>**2**<br>– | **13.5 s**<br>28.8 s<br>– |
| NVIDIA RTX 3060 | 1024x1024, 4-bit | Multimodal.cpp<br>stable-⁠diffusion.cpp<br>PyTorch | 42.2 s<br>**35.8 s**<br>NOT RUN: out of GPU memory | **7.29 GiB**<br>11.6 GiB<br>– | **0**<br>**0**<br>– | **43.8 s**<br>53.7 s<br>– |
| NVIDIA RTX 4090 | 512x512, 16-bit | Multimodal.cpp<br>stable-⁠diffusion.cpp<br>PyTorch | **2.55 s**<br>3.95 s<br>38.2 s | **18.4 GiB**<br>23.0 GiB<br>19.2 GiB | **11**<br>7<br>0 | 20.9 s<br>**18.1 s**<br>196 s |
| NVIDIA RTX 4090 | 1024x1024, 16-bit | Multimodal.cpp<br>stable-⁠diffusion.cpp<br>PyTorch | **9.49 s**<br>11.1 s<br>42.7 s | **19.7 GiB**<br>23.0 GiB<br>22.9 GiB | **3**<br>2<br>0 | **22.9 s**<br>27.0 s<br>217 s |
| NVIDIA RTX 4090 | 512x512, 8-bit FP8 | Multimodal.cpp<br>stable-⁠diffusion.cpp<br>PyTorch | 2.82 s<br>**2.21 s**<br>3.24 s | **9.87 GiB**<br>22.7 GiB<br>20.8 GiB | 10<br>**13**<br>9 | **12.2 s**<br>13.0 s<br>387 s |
| NVIDIA RTX 4090 | 1024x1024, 8-bit FP8 | Multimodal.cpp<br>stable-⁠diffusion.cpp<br>PyTorch | 9.58 s<br>**8.11 s**<br>11.6 s | **11.1 GiB**<br>23.0 GiB<br>22.9 GiB | **3**<br>**3**<br>2 | **18.0 s**<br>18.8 s<br>387 s |
| NVIDIA RTX 4090 | 512x512, 8-bit Q8_0 | Multimodal.cpp<br>stable-⁠diffusion.cpp<br>PyTorch | **2.37 s**<br>2.40 s<br>– | **10.6 GiB**<br>23.0 GiB<br>– | **12**<br>**12**<br>– | 16.2 s<br>**12.2 s**<br>– |
| NVIDIA RTX 4090 | 1024x1024, 8-bit Q8_0 | Multimodal.cpp<br>stable-⁠diffusion.cpp<br>PyTorch | 8.94 s<br>**7.70 s**<br>– | **11.8 GiB**<br>23.0 GiB<br>– | **3**<br>**3**<br>– | 24.9 s<br>**17.6 s**<br>– |
| NVIDIA RTX 4090 | 512x512, 4-bit | Multimodal.cpp<br>stable-⁠diffusion.cpp<br>PyTorch | **1.86 s**<br>2.15 s<br>2.64 s | 19.2 GiB<br>20.9 GiB<br>**12.7 GiB** | **16**<br>13<br>11 | **4.93 s**<br>7.53 s<br>174 s |
| NVIDIA RTX 4090 | 1024x1024, 4-bit | Multimodal.cpp<br>stable-⁠diffusion.cpp<br>PyTorch | 8.58 s<br>**7.65 s**<br>10.9 s | 20.5 GiB<br>23.1 GiB<br>**18.1 GiB** | **3**<br>**3**<br>2 | **11.1 s**<br>13.1 s<br>155 s |
| AMD Radeon RX 7900 XTX | 512x512, 16-bit | Multimodal.cpp<br>stable-⁠diffusion.cpp<br>PyTorch | **4.66 s**<br>10.1 s<br>NOT RUN: out of host memory | **18.3 GiB**<br>21.7 GiB<br>– | **6**<br>2<br>– | 23.2 s<br>**23.0 s**<br>– |
| AMD Radeon RX 7900 XTX | 1024x1024, 16-bit | Multimodal.cpp<br>stable-⁠diffusion.cpp<br>PyTorch | **19.1 s**<br>36.0 s<br>NOT RUN: out of host memory | **19.2 GiB**<br>20.7 GiB<br>– | **1**<br>0<br>– | **31.2 s**<br>47.5 s<br>– |
| AMD Radeon RX 7900 XTX | 512x512, 8-bit FP8 | Multimodal.cpp<br>stable-⁠diffusion.cpp<br>PyTorch | 7.02 s<br>**5.85 s**<br>7.23 s | **9.78 GiB**<br>22.3 GiB<br>20.2 GiB | 4<br>**5**<br>4 | **23.3 s**<br>61.0 s<br>348 s |
| AMD Radeon RX 7900 XTX | 1024x1024, 8-bit FP8 | Multimodal.cpp<br>stable-⁠diffusion.cpp<br>PyTorch | **21.4 s**<br>21.8 s<br>NOT RUN: out of GPU memory | **10.6 GiB**<br>23.0 GiB<br>– | **1**<br>**1**<br>– | 54.5 s<br>**38.3 s**<br>– |
| AMD Radeon RX 7900 XTX | 512x512, 8-bit Q8_0 | Multimodal.cpp<br>stable-⁠diffusion.cpp<br>PyTorch | **4.97 s**<br>5.13 s<br>– | **10.5 GiB**<br>21.9 GiB<br>– | **6**<br>5<br>– | 12.9 s<br>**12.8 s**<br>– |
| AMD Radeon RX 7900 XTX | 1024x1024, 8-bit Q8_0 | Multimodal.cpp<br>stable-⁠diffusion.cpp<br>PyTorch | **20.1 s**<br>20.4 s<br>– | **11.4 GiB**<br>22.7 GiB<br>– | **1**<br>**1**<br>– | 53.4 s<br>**28.4 s**<br>– |
| AMD Radeon RX 7900 XTX | 512x512, 4-bit | Multimodal.cpp<br>stable-⁠diffusion.cpp<br>PyTorch | **4.62 s**<br>4.89 s<br>7.27 s | 19.4 GiB<br>20.3 GiB<br>**13.8 GiB** | **6**<br>**6**<br>4 | 24.9 s<br>**10.4 s**<br>180 s |
| AMD Radeon RX 7900 XTX | 1024x1024, 4-bit | Multimodal.cpp<br>stable-⁠diffusion.cpp<br>PyTorch | **19.1 s**<br>20.8 s<br>27.6 s | **20.5 GiB**<br>22.9 GiB<br>22.2 GiB | **1**<br>**1**<br>**1** | 38.2 s<br>**26.0 s**<br>338 s |
