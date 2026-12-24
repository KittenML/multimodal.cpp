# IndicConformer 600M benchmarks

[All benchmarks](../benchmarks.md) · [How we measured](../benchmarks.md#how-we-measured) · [Run this model](../models/indicconformer.md)

![Results of IndicConformer 600M on each device, for every engine](indicconformer-600m.png)

## All results

| Device | Setup | Engine | Time to finish | Peak memory | Real-time users |
|---|---|---|---|---|---|
| Ryzen 5 3600 CPU | 32-bit | Multimodal.cpp<br>IndicConformer.cpp<br>PyTorch | **670 ms**<br>1.73 s<br>1.02 s | **2.39 GiB**<br>2.52 GiB<br>5.62 GiB | **8**<br>4<br>4 |
| NVIDIA RTX 4090 | 32-bit | Multimodal.cpp<br>IndicConformer.cpp<br>PyTorch | **38.0 ms**<br>87.9 ms<br>48.4 ms | **2.70 GiB**<br>2.85 GiB<br>3.02 GiB | – |
| AMD Radeon RX 7900 XTX | 32-bit | Multimodal.cpp<br>IndicConformer.cpp<br>PyTorch | **57.7 ms**<br>125 ms<br>443 ms | **2.50 GiB**<br>2.66 GiB<br>3.04 GiB | **64**<br>32<br>32 |
| Galaxy S25 | 32-bit | Multimodal.cpp<br>IndicConformer.cpp<br>Original ONNX app | **1.09 s**<br>1.70 s<br>1.21 s | **2.33 GiB**<br>2.43 GiB<br>2.40 GiB | – |
| iPhone 17 Pro | 16-bit | Multimodal.cpp<br>IndicConformer.cpp | **116 ms**<br>195 ms | **1.45 GiB**<br>2.96 GiB | **96**<br>64 |
| Apple M6 Mac CPU | 32-bit | Multimodal.cpp<br>IndicConformer.cpp<br>PyTorch | **291 ms**<br>2.48 s<br>618 ms | **2.46 GiB**<br>2.54 GiB<br>3.79 GiB | **16**<br>2<br>8 |
| Apple M6 Mac GPU | 32-bit | Multimodal.cpp<br>IndicConformer.cpp<br>PyTorch | **63.9 ms**<br>139 ms<br>182 ms | **2.37 GiB**<br>4.83 GiB<br>5.95 GiB | – |
