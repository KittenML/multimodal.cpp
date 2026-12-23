# Nemotron 3.5 ASR benchmarks

[All benchmarks](../benchmarks.md) · [How we measured](../benchmarks.md#how-we-measured) · [Run this model](../models/nemotron-asr.md)

![Results of Nemotron 3.5 ASR on each device, for every engine](nemotron-3-5-asr.png)

## All results

| Device | Setup | Engine | Time to finish | Peak memory | Real-time users |
|---|---|---|---|---|---|
| EPYC 9V74 CPU | 32-bit | Multimodal.cpp<br>audio.cpp<br>PyTorch | **693 ms**<br>1.47 s<br>1.59 s | **2.53 GiB**<br>2.85 GiB<br>5.97 GiB | **18**<br>10<br>11 |
| NVIDIA RTX 4090 | 32-bit | Multimodal.cpp<br>audio.cpp<br>PyTorch | **46.0 ms**<br>89.0 ms<br>57.0 ms | 2.94 GiB<br>2.98 GiB<br>3.75 GiB | **949**<br>121<br>664 |
