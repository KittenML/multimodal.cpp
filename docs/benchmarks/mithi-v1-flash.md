# Mithi V1 Flash benchmarks

[All benchmarks](../benchmarks.md) · [How we measured](../benchmarks.md#how-we-measured) · [Run this model](../models/mithi.md)

![Results of Mithi V1 Flash on each device](mithi-v1-flash.png)

## All results

| Device | Setup | Engine | Time to finish | RTF | Peak memory | Real-time users |
|---|---|---|---|---|---|---|
| Ryzen 9 7950X3D CPU | 32-bit | Multimodal.cpp<br>PyTorch | **1.30 s**<br>4.80 s | –<br>– | 3.84 GiB<br>**3.07 GiB** | **2**<br>0 |
| NVIDIA RTX 4090 | 32-bit | Multimodal.cpp<br>PyTorch | **126 ms**<br>1.27 s | 0.0075<br>0.070 | 4.21 GiB<br>**1.39 GiB** | **39**<br>3 |
| AMD Radeon RX 7900 XTX | 32-bit | Multimodal.cpp<br>PyTorch | **387 ms**<br>5.89 s | –<br>– | 5.71 GiB<br>**2.46 GiB** | **14**<br>0 |
