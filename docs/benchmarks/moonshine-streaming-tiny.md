# Moonshine Streaming Tiny benchmarks

[All benchmarks](../benchmarks.md) · [How we measured](../benchmarks.md#how-we-measured) · [Run this model](../models/moonshine.md)

![Results of Moonshine Streaming Tiny on each device](moonshine-streaming-tiny.png)

## All results

| Device | Setup | Engine | Time to finish | Peak memory | Real-time users | Cold start |
|---|---|---|---|---|---|---|
| EPYC 9654 CPU | 32-bit | Multimodal.cpp<br>audio.cpp<br>PyTorch | **146 ms**<br>1.02 s<br>808 ms | **312 MiB**<br>344 MiB<br>568 MiB | **121**<br>39<br>34 | **0.2 s**<br>0.7 s<br>4.2 s |
| EPYC 9654 CPU | 16-bit, F16 | Multimodal.cpp<br>audio.cpp<br>PyTorch | **129 ms**<br>488 ms<br>2.02 s | **230 MiB**<br>266 MiB<br>547 MiB | **134**<br>50<br>6 | **0.2 s**<br>0.6 s<br>5.0 s |
| EPYC 9654 CPU | 16-bit, BF16 | Multimodal.cpp<br>PyTorch | **149 ms**<br>466 ms | **239 MiB**<br>622 MiB | **121**<br>39 | **0.2 s**<br>4.0 s |
| EPYC 9654 CPU | 8-bit | Multimodal.cpp<br>audio.cpp<br>Original ONNX app | **154 ms**<br>757 ms<br>710 ms | **207 MiB**<br>223 MiB<br>523 MiB | 126<br>39<br>**134** | **0.2 s**<br>0.3 s<br>0.7 s |
| NVIDIA RTX 4090 | 32-bit | Multimodal.cpp<br>audio.cpp<br>PyTorch | **42.2 ms**<br>74.5 ms<br>454 ms | **647 MiB**<br>707 MiB<br>743 MiB | **1584**<br>236<br>194 | 0.6 s<br>0.6 s<br>6.4 s |
| NVIDIA RTX 4090 | 16-bit, F16 | Multimodal.cpp<br>audio.cpp<br>PyTorch | **39.1 ms**<br>68.5 ms<br>453 ms | **589 MiB**<br>615 MiB<br>653 MiB | **1652**<br>306<br>364 | **0.4 s**<br>0.7 s<br>4.9 s |
| NVIDIA RTX 4090 | 16-bit, BF16 | Multimodal.cpp<br>PyTorch | **38.4 ms**<br>444 ms | **591 MiB**<br>653 MiB | **1610**<br>309 | **0.6 s**<br>5.8 s |
| NVIDIA RTX 4090 | 8-bit | Multimodal.cpp<br>audio.cpp | **39.2 ms**<br>64.8 ms | 565 MiB<br>571 MiB | **1486**<br>250 | 0.5 s<br>**0.4 s** |
| AMD Radeon RX 7900 XTX | 32-bit | Multimodal.cpp<br>audio.cpp<br>PyTorch | **84.4 ms**<br>107 ms<br>244 ms | **519 MiB**<br>582 MiB<br>829 MiB | **510**<br>85<br>27 | **0.9 s**<br>1.0 s<br>7.9 s |
| AMD Radeon RX 7900 XTX | 16-bit, F16 | Multimodal.cpp<br>audio.cpp<br>PyTorch | **73.6 ms**<br>103 ms<br>230 ms | **450 MiB**<br>468 MiB<br>661 MiB | **573**<br>85<br>27 | **0.7 s**<br>0.9 s<br>7.5 s |
| AMD Radeon RX 7900 XTX | 16-bit, BF16 | Multimodal.cpp<br>PyTorch | **75.9 ms**<br>231 ms | **470 MiB**<br>668 MiB | **568**<br>27 | **1.0 s**<br>7.6 s |
| AMD Radeon RX 7900 XTX | 8-bit | Multimodal.cpp<br>audio.cpp | **90.5 ms**<br>113 ms | **422 MiB**<br>431 MiB | **548**<br>79 | 0.7 s<br>0.7 s |
| Galaxy S25 | 32-bit | Multimodal.cpp<br>audio.cpp | **360 ms**<br>399 ms | **253 MiB**<br>319 MiB | **32**<br>22 | **0.5 s**<br>0.7 s |
| iPhone 17 Pro | 32-bit | Multimodal.cpp<br>audio.cpp | **195 ms**<br>223 ms | **231 MiB**<br>336 MiB | – | 1.9 s<br>**1.8 s** |
| iPhone 17 Pro | 16-bit, F16 | Multimodal.cpp<br>audio.cpp | **162 ms**<br>179 ms | **163 MiB**<br>356 MiB | – | 1.8 s<br>1.8 s |
| iPhone 17 Pro | 8-bit | Multimodal.cpp<br>audio.cpp<br>Original ONNX app | **149 ms**<br>165 ms<br>502 ms | **137 MiB**<br>247 MiB<br>551 MiB | – | 1.8 s<br>1.8 s<br>– |
| Apple M6 Mac CPU | 32-bit, footprint / resident | Multimodal.cpp<br>audio.cpp<br>PyTorch | **74.3 ms**<br>99.5 ms<br>134 ms | **96 / 265 MiB**<br>432 / 633 MiB<br>457 / 665 MiB | – | **0.2 s**<br>0.3 s<br>3.3 s |
| Apple M6 Mac GPU | 32-bit, footprint / with model files | Multimodal.cpp<br>audio.cpp<br>PyTorch | **85.7 ms**<br>101 ms<br>102 ms | **235 / 394 MiB**<br>359 / 513 MiB<br>1.47 / 1.47 GiB | – | **0.2 s**<br>0.3 s<br>3.4 s |
