# FLUX.2 Klein benchmarks

[All benchmarks](../benchmarks.md) · [How we measured](../benchmarks.md#how-we-measured) · [Run this model](../models/flux2.md)

![Results of FLUX.2 Klein on each device, for every engine](flux-2-klein.png)

## All results

| Device | Setup | Engine | Time to finish | Peak memory | Real-time users | Cold start |
|---|---|---|---|---|---|---|
| R9 7940HX CPU, 8 cores | 256x256, 16-bit | Multimodal.cpp<br>stable-⁠diffusion.cpp<br>PyTorch | 34.0 s<br>39.8 s<br>**12.8 s** | **12.8 GiB**<br>15.8 GiB<br>15.8 GiB | – | 41.3 s<br>41.7 s<br>**22.8 s** |
| R9 7940HX CPU, 8 cores | 256x256 editing, 16-bit | Multimodal.cpp<br>stable-⁠diffusion.cpp<br>PyTorch | 45.4 s<br>43.6 s<br>**16.8 s** | **12.8 GiB**<br>15.8 GiB<br>15.8 GiB | – | – |
| NVIDIA L4 | 512x512, 16-bit | Multimodal.cpp<br>stable-⁠diffusion.cpp<br>PyTorch | **968 ms**<br>1.63 s<br>1.07 s | **14.3 GiB**<br>16.7 GiB<br>19.5 GiB | – | – |
| NVIDIA L4 | 1024x1024, 16-bit | Multimodal.cpp<br>stable-⁠diffusion.cpp<br>PyTorch | **3.21 s**<br>5.07 s<br>3.40 s | **14.3 GiB**<br>16.7 GiB<br>19.5 GiB | **9**<br>5<br>8 | **6.2 s**<br>8.4 s<br>18.0 s |
| NVIDIA L4 | 1024x1024 editing, 16-bit | Multimodal.cpp<br>stable-⁠diffusion.cpp<br>PyTorch | **6.54 s**<br>9.77 s<br>6.91 s | **14.3 GiB**<br>16.7 GiB<br>19.5 GiB | – | – |
| AMD Radeon RX 7900 XTX | 512x512, 16-bit | Multimodal.cpp<br>stable-⁠diffusion.cpp<br>PyTorch | **857 ms**<br>1.22 s<br>899 ms | **17.2 GiB**<br>18.1 GiB<br>– | – | – |
| AMD Radeon RX 7900 XTX | 1024x1024, 16-bit | Multimodal.cpp<br>stable-⁠diffusion.cpp<br>PyTorch | **2.72 s**<br>3.84 s<br>3.37 s | **17.2 GiB**<br>18.1 GiB<br>– | – | 15.3 s<br>**9.5 s**<br>39.4 s |
| AMD Radeon RX 7900 XTX | 1024x1024 editing, 16-bit | Multimodal.cpp<br>stable-⁠diffusion.cpp<br>PyTorch | **5.26 s**<br>7.33 s<br>– | **17.2 GiB**<br>18.1 GiB<br>– | – | – |
| Apple M6 Mac GPU | 512x512, 4-bit | Multimodal.cpp<br>stable-⁠diffusion.cpp<br>PyTorch | 5.57 s<br>5.52 s<br>38.8 s | **7.76 GiB**<br>13.0 GiB<br>15.3 GiB | – | **16.4 s**<br>50.5 s<br>42.1 s |
| Apple M6 Mac GPU | 512x512 editing, 4-bit | Multimodal.cpp<br>stable-⁠diffusion.cpp<br>PyTorch | **9.78 s**<br>10.0 s<br>70.4 s | **7.76 GiB**<br>13.0 GiB<br>15.3 GiB | – | – |
