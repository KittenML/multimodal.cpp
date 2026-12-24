# AST AudioSet benchmarks

[All benchmarks](../benchmarks.md) · [How we measured](../benchmarks.md#how-we-measured) · [Run this model](../models/ast.md)

![Results of AST AudioSet on each device, for every engine](ast-audioset.png)

## All results

| Device | Setup | Engine | Time to finish | Peak memory | Real-time users | Cold start |
|---|---|---|---|---|---|---|
| EPYC 9V74 CPU | 32-bit | Multimodal.cpp<br>audio.cpp<br>PyTorch | **381 ms**<br>1.48 s<br>402 ms | **388 MiB**<br>431 MiB<br>836 MiB | **27**<br>7<br>25 | – |
| NVIDIA RTX 4090 | 32-bit | Multimodal.cpp<br>audio.cpp<br>PyTorch | 16.0 ms<br>18.6 ms<br>**15.2 ms** | **801 MiB**<br>861 MiB<br>905 MiB | 700<br>593+<br>1031+ | – |
| Galaxy S25 | 32-bit | Multimodal.cpp<br>audio.cpp<br>PyTorch | **1.33 s**<br>3.58 s<br>1.51 s | **382 MiB**<br>432 MiB<br>916 MiB | **8**<br>3<br>6 | **1.0 s**<br>2.4 s<br>3.8 s |
| iPhone 17 Pro | 32-bit | Multimodal.cpp<br>audio.cpp<br>Original ONNX app | **130 ms**<br>172 ms<br>1.27 s | 409 MiB<br>**386 MiB**<br>572 MiB | – | **1.9 s**<br>2.1 s<br>2.9 s |
| iPhone 17 Pro | 16-bit, F16 | Multimodal.cpp<br>audio.cpp<br>Original ONNX app | 127 ms<br>171 ms<br>**89.9 ms** | **248 MiB**<br>255 MiB<br>3.30 GiB | **40**<br>29<br>– | **1.8 s**<br>2.0 s<br>– |
| iPhone 17 Pro | 16-bit, BF16 | Multimodal.cpp<br>audio.cpp | **158 ms**<br>198 ms | **246 MiB**<br>255 MiB | **30**<br>20 | 2.4 s<br>2.4 s |
| iPhone 17 Pro | 8-bit | Multimodal.cpp<br>audio.cpp | **129 ms**<br>174 ms | 171 MiB<br>173 MiB | **34**<br>24 | **2.4 s**<br>2.4 s |
