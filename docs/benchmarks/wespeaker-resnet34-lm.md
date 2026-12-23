# WeSpeaker ResNet34-LM benchmarks

[All benchmarks](../benchmarks.md) · [How we measured](../benchmarks.md#how-we-measured) · [Run this model](../models/wespeaker.md)

![Results of WeSpeaker ResNet34-LM on each device, for every engine](wespeaker-resnet34-lm.png)

## All results

| Device | Setup | Engine | Time to finish | Peak memory | Real-time users | Cold start |
|---|---|---|---|---|---|---|
| EPYC 9V74 CPU | 32-bit | Multimodal.cpp<br>audio.cpp<br>ONNX Runtime<br>PyTorch | **65.4 ms**<br>799 ms<br>124 ms<br>819 ms | **213 MiB**<br>444 MiB<br>597 MiB<br>1.03 GiB | **278**<br>23<br>191<br>149 | **0.1 s**<br>0.4 s<br>2.7 s<br>8.8 s |
| EPYC 9V74 CPU | 16-bit | Multimodal.cpp<br>PyTorch | **47.7 ms**<br>451 ms | **195 MiB**<br>860 MiB | **420**<br>275 | **0.1 s**<br>8.0 s |
| NVIDIA RTX 4090 | 32-bit | Multimodal.cpp<br>audio.cpp<br>ONNX Runtime<br>PyTorch | **13.9 ms**<br>65.7 ms<br>27.0 ms<br>16.7 ms | **536 MiB**<br>826 MiB<br>684 MiB<br>8.67 GiB | **3100**<br>1700<br>2757<br>107 | **0.5 s**<br>0.6 s<br>2.9 s<br>8.3 s |
| NVIDIA RTX 4090 | 16-bit | Multimodal.cpp<br>PyTorch | **15.7 ms**<br>22.4 ms | **554 MiB**<br>1.11 GiB | **3584**<br>179 | **0.6 s**<br>9.2 s |
