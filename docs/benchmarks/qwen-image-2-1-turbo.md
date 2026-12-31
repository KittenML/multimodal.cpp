# Qwen Image 2.1 Turbo benchmarks

[All benchmarks](../benchmarks.md) · [How we measured](../benchmarks.md#how-we-measured) · [Run this model](../models/qwen-image.md)

![Results of Qwen Image 2.1 Turbo on each device, for every engine](qwen-image-2-1-turbo.png)

## All results

| Device | Setup | Engine | Time to finish | Peak memory | Real-time users | Cold start |
|---|---|---|---|---|---|---|
| EPYC 9654 CPU, 16 cores | 256x256, 32-bit | Multimodal.cpp<br>stable-⁠diffusion.cpp<br>PyTorch | **22.1 s**<br>68.5 s<br>30.3 s | **15.7 GiB**<br>42.1 GiB<br>42.6 GiB | – | **37.7 s**<br>107 s<br>– |
| EPYC 9654 CPU, 16 cores | 256x256, 16-bit | Multimodal.cpp<br>stable-⁠diffusion.cpp<br>PyTorch | 11.3 s<br>43.6 s<br>11.3 s | **28.2 GiB**<br>28.8 GiB<br>29.2 GiB | – | **30.3 s**<br>55.4 s<br>– |
| EPYC 9654 CPU, 16 cores | 256x256, 16-bit float | Multimodal.cpp<br>stable-⁠diffusion.cpp<br>PyTorch | **21.8 s**<br>51.4 s<br>78.9 s | **15.8 GiB**<br>28.8 GiB<br>29.2 GiB | – | **35.1 s**<br>83.2 s<br>– |
| EPYC 9654 CPU, 16 cores | 256x256, 8-bit | Multimodal.cpp<br>stable-⁠diffusion.cpp<br>PyTorch | **12.5 s**<br>51.7 s<br>16.5 s | **9.44 GiB**<br>22.6 GiB<br>23.0 GiB | – | **20.2 s**<br>71.1 s<br>– |
| EPYC 9654 CPU, 16 cores | 256x256, 4-bit | Multimodal.cpp<br>stable-⁠diffusion.cpp<br>PyTorch | **10.8 s**<br>16.5 s<br>21.7 s | **6.27 GiB**<br>19.3 GiB<br>20.6 GiB | – | **20.4 s**<br>29.5 s<br>– |
| NVIDIA RTX 4090 | 256x256, 32-bit | Multimodal.cpp<br>stable-⁠diffusion.cpp<br>PyTorch | **7.00 s**<br>11.9 s<br>25.0 s | **2.86 GiB**<br>23.1 GiB<br>4.95 GiB | – | 45.5 s<br>**32.9 s**<br>60.5 s |
| NVIDIA RTX 4090 | 512x512, 32-bit | Multimodal.cpp<br>stable-⁠diffusion.cpp<br>PyTorch | **5.50 s**<br>10.6 s<br>22.4 s | **3.72 GiB**<br>23.0 GiB<br>7.54 GiB | – | 48.3 s<br>**33.8 s**<br>53.0 s |
| NVIDIA RTX 4090 | 512x512 editing, 32-bit | Multimodal.cpp<br>stable-⁠diffusion.cpp<br>PyTorch | **5.63 s**<br>10.9 s<br>20.6 s | **4.83 GiB**<br>23.0 GiB<br>8.77 GiB | – | 49.3 s<br>**36.2 s**<br>51.4 s |
| NVIDIA RTX 4090 | 1024x1024, 32-bit | Multimodal.cpp<br>stable-⁠diffusion.cpp<br>PyTorch | **10.9 s**<br>17.9 s<br>39.0 s | **4.23 GiB**<br>23.0 GiB<br>16.4 GiB | **3**<br>1<br>0 | 47.5 s<br>**37.6 s**<br>52.1 s |
| NVIDIA RTX 4090 | 1024x1024 editing, 32-bit | Multimodal.cpp<br>stable-⁠diffusion.cpp<br>PyTorch | **10.0 s**<br>18.6 s<br>24.0 s | **6.98 GiB**<br>23.1 GiB<br>23.6 GiB | – | 48.0 s<br>**37.0 s**<br>53.3 s |
| NVIDIA RTX 4090 | 256x256, 16-bit | Multimodal.cpp<br>stable-⁠diffusion.cpp<br>PyTorch | 1.01 s<br>1.51 s<br>995 ms | 14.5 GiB<br>14.6 GiB<br>16.3 GiB | – | 14.0 s<br>**12.8 s**<br>47.5 s |
| NVIDIA RTX 4090 | 256x256, 16-bit float | Multimodal.cpp<br>stable-⁠diffusion.cpp<br>PyTorch | 997 ms<br>1.52 s<br>1.00 s | 14.5 GiB<br>14.7 GiB<br>16.3 GiB | – | **8.8 s**<br>10.4 s<br>45.2 s |
| NVIDIA RTX 4090 | 512x512, 16-bit | Multimodal.cpp<br>stable-⁠diffusion.cpp<br>PyTorch | **1.57 s**<br>2.43 s<br>1.67 s | **14.4 GiB**<br>14.8 GiB<br>18.1 GiB | 19<br>13<br>**20** | **15.5 s**<br>26.5 s<br>46.4 s |
| NVIDIA RTX 4090 | 512x512, 16-bit float | Multimodal.cpp<br>stable-⁠diffusion.cpp<br>PyTorch | 1.75 s<br>2.28 s<br>1.75 s | **14.4 GiB**<br>14.8 GiB<br>18.1 GiB | – | **9.5 s**<br>11.1 s<br>44.5 s |
| NVIDIA RTX 4090 | 512x512 editing, 16-bit | Multimodal.cpp<br>stable-⁠diffusion.cpp<br>PyTorch | **1.75 s**<br>2.84 s<br>1.90 s | 15.9 GiB<br>16.0 GiB<br>18.6 GiB | – | 14.3 s<br>14.3 s<br>43.4 s |
| NVIDIA RTX 4090 | 512x512 editing, 16-bit float | Multimodal.cpp<br>stable-⁠diffusion.cpp<br>PyTorch | 2.22 s<br>2.81 s<br>2.18 s | 15.9 GiB<br>16.0 GiB<br>18.6 GiB | – | **9.2 s**<br>12.0 s<br>51.0 s |
| NVIDIA RTX 4090 | 1024x1024, 16-bit | Multimodal.cpp<br>stable-⁠diffusion.cpp<br>PyTorch | **4.12 s**<br>6.55 s<br>5.04 s | 15.3 GiB<br>15.2 GiB<br>23.3 GiB | **7**<br>4<br>5 | **12.1 s**<br>13.9 s<br>51.7 s |
| NVIDIA RTX 4090 | 1024x1024, 16-bit float | Multimodal.cpp<br>stable-⁠diffusion.cpp<br>PyTorch | **4.51 s**<br>5.97 s<br>5.44 s | **15.0 GiB**<br>15.5 GiB<br>23.5 GiB | – | **11.9 s**<br>13.1 s<br>49.5 s |
| NVIDIA RTX 4090 | 1024x1024 editing, 16-bit | Multimodal.cpp<br>stable-⁠diffusion.cpp<br>PyTorch | **6.03 s**<br>9.03 s<br>36.9 s | **18.7 GiB**<br>20.1 GiB<br>20.3 GiB | **5**<br>3<br>1 | **17.5 s**<br>18.9 s<br>55.1 s |
| NVIDIA RTX 4090 | 1024x1024 editing, 16-bit float | Multimodal.cpp<br>stable-⁠diffusion.cpp<br>PyTorch | **5.80 s**<br>7.94 s<br>34.2 s | **18.7 GiB**<br>19.7 GiB<br>20.3 GiB | – | **18.2 s**<br>19.6 s<br>66.2 s |
| NVIDIA RTX 4090 | 256x256, 8-bit | Multimodal.cpp<br>stable-⁠diffusion.cpp<br>PyTorch | 1.17 s<br>**590 ms**<br>1.39 s | **8.82 GiB**<br>14.6 GiB<br>10.1 GiB | – | 9.7 s<br>**9.4 s**<br>39.6 s |
| NVIDIA RTX 4090 | 512x512, 8-bit | Multimodal.cpp<br>stable-⁠diffusion.cpp<br>PyTorch | 1.56 s<br>**1.33 s**<br>1.89 s | **9.71 GiB**<br>14.7 GiB<br>11.9 GiB | **37**<br>22<br>16 | **6.8 s**<br>7.1 s<br>47.5 s |
| NVIDIA RTX 4090 | 512x512 editing, 8-bit | Multimodal.cpp<br>stable-⁠diffusion.cpp<br>PyTorch | **1.75 s**<br>1.86 s<br>2.14 s | **11.1 GiB**<br>16.0 GiB<br>12.4 GiB | – | **10.7 s**<br>11.8 s<br>52.1 s |
| NVIDIA RTX 4090 | 1024x1024, 8-bit | Multimodal.cpp<br>stable-⁠diffusion.cpp<br>PyTorch | **4.09 s**<br>4.54 s<br>4.98 s | **10.1 GiB**<br>15.2 GiB<br>18.9 GiB | **8**<br>6<br>6 | **9.6 s**<br>11.7 s<br>52.5 s |
| NVIDIA RTX 4090 | 1024x1024 editing, 8-bit | Multimodal.cpp<br>stable-⁠diffusion.cpp<br>PyTorch | **5.51 s**<br>6.92 s<br>26.3 s | **13.1 GiB**<br>16.7 GiB<br>20.2 GiB | – | **10.7 s**<br>14.0 s<br>65.8 s |
| NVIDIA RTX 4090 | 256x256, 4-bit | Multimodal.cpp<br>stable-⁠diffusion.cpp<br>PyTorch | 786 ms<br>**610 ms**<br>1.14 s | **5.52 GiB**<br>14.6 GiB<br>6.83 GiB | – | 5.8 s<br>**5.4 s**<br>38.6 s |
| NVIDIA RTX 4090 | 512x512, 4-bit | Multimodal.cpp<br>stable-⁠diffusion.cpp<br>PyTorch | 1.58 s<br>**1.21 s**<br>1.82 s | **6.42 GiB**<br>14.7 GiB<br>8.59 GiB | – | 9.0 s<br>**8.7 s**<br>37.3 s |
| NVIDIA RTX 4090 | 512x512 editing, 4-bit | Multimodal.cpp<br>stable-⁠diffusion.cpp<br>PyTorch | 1.72 s<br>**1.61 s**<br>2.10 s | **7.68 GiB**<br>15.9 GiB<br>9.52 GiB | – | 10.0 s<br>**8.5 s**<br>41.2 s |
| NVIDIA RTX 4090 | 1024x1024, 4-bit | Multimodal.cpp<br>stable-⁠diffusion.cpp<br>PyTorch | 4.69 s<br>**4.59 s**<br>5.44 s | **7.12 GiB**<br>15.2 GiB<br>15.7 GiB | **8**<br>5<br>5 | 12.0 s<br>12.1 s<br>37.2 s |
| NVIDIA RTX 4090 | 1024x1024 editing, 4-bit | Multimodal.cpp<br>stable-⁠diffusion.cpp<br>PyTorch | **5.17 s**<br>6.45 s<br>18.0 s | **10.2 GiB**<br>16.7 GiB<br>20.3 GiB | – | **16.3 s**<br>16.8 s<br>54.6 s |
| AMD Radeon RX 7900 XTX | 512x512, 16-bit | Multimodal.cpp<br>stable-⁠diffusion.cpp<br>PyTorch | **2.97 s**<br>6.05 s<br>3.59 s | **14.5 GiB**<br>23.4 GiB<br>20.4 GiB | 10<br>5<br>10 | **9.1 s**<br>14.0 s<br>39.6 s |
| AMD Radeon RX 7900 XTX | 1024x1024, 16-bit | Multimodal.cpp<br>stable-⁠diffusion.cpp<br>PyTorch | **9.63 s**<br>21.7 s<br>13.0 s | **15.2 GiB**<br>23.5 GiB<br>19.9 GiB | **3**<br>1<br>2 | **15.7 s**<br>28.4 s<br>48.3 s |
| Galaxy S25 | 512x512, 4-bit | Multimodal.cpp<br>stable-⁠diffusion.cpp | 681 s<br>**667 s** | **6.52 GiB**<br>7.63 GiB | 0<br>0 | 681 s<br>**667 s** |
