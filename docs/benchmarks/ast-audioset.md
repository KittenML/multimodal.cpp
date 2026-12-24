# AST AudioSet benchmarks

[All benchmarks](../benchmarks.md) · [How we measured](../benchmarks.md#how-we-measured) · [Run this model](../models/ast.md)

![Results of AST AudioSet on each device, for every engine](ast-audioset.png)

## All results

| Device | Setup | Engine | Time to finish | Peak memory | Real-time users | Cold start |
|---|---|---|---|---|---|---|
| EPYC 9V74 CPU | 32-bit | Multimodal.cpp<br>audio.cpp<br>PyTorch | **381 ms**<br>1.48 s<br>402 ms | **388 MiB**<br>431 MiB<br>836 MiB | **27**<br>7<br>25 | – |
| EPYC 9575F CPU | 16-bit, F16 | Multimodal.cpp<br>audio.cpp<br>PyTorch | **219 ms**<br>1.42 s<br>1.42 s | 278 MiB<br>**272 MiB**<br>846 MiB | – | **0.5 s**<br>1.5 s<br>5.5 s |
| EPYC 9575F CPU | 16-bit, BF16 | Multimodal.cpp<br>audio.cpp<br>PyTorch | **154 ms**<br>1.05 s<br>179 ms | 284 MiB<br>**275 MiB**<br>845 MiB | – | **0.5 s**<br>1.1 s<br>3.4 s |
| NVIDIA RTX 4090 | 32-bit | Multimodal.cpp<br>audio.cpp<br>PyTorch | 16.0 ms<br>18.6 ms<br>**15.2 ms** | **801 MiB**<br>861 MiB<br>905 MiB | 700<br>593+<br>1031+ | – |
| NVIDIA RTX 4090 | 16-bit, F16 | Multimodal.cpp<br>audio.cpp<br>PyTorch | **10.8 ms**<br>17.5 ms<br>21.1 ms | **660 MiB**<br>709 MiB<br>699 MiB | **2770**<br>678<br>– | 0.8 s<br>**0.7 s**<br>7.3 s |
| NVIDIA RTX 4090 | 16-bit, BF16 | Multimodal.cpp<br>audio.cpp<br>PyTorch | **10.9 ms**<br>17.6 ms<br>23.1 ms | **661 MiB**<br>677 MiB<br>699 MiB | **2548**<br>703<br>– | 0.8 s<br>0.8 s<br>7.3 s |
| NVIDIA RTX 4090 | 8-bit | Multimodal.cpp<br>audio.cpp<br>PyTorch | **11.0 ms**<br>18.1 ms<br>46.7 ms | **591 MiB**<br>645 MiB<br>653 MiB | **2417**<br>653<br>– | 0.7 s<br>**0.7 s**<br>9.5 s |
| AMD Radeon RX 7900 XTX | 32-bit | Multimodal.cpp<br>audio.cpp<br>PyTorch | **24.7 ms**<br>37.7 ms<br>43.6 ms | 684 MiB<br>695 MiB<br>862 MiB | **455**<br>290<br>420 | 1.1 s<br>1.2 s<br>6.7 s |
| Galaxy S25 | 32-bit | Multimodal.cpp<br>audio.cpp<br>PyTorch | **1.33 s**<br>3.58 s<br>1.51 s | **382 MiB**<br>432 MiB<br>916 MiB | 6<br>3<br>6 | **1.0 s**<br>2.4 s<br>3.8 s |
| Galaxy S25 | 16-bit, F16 | Multimodal.cpp<br>audio.cpp<br>PyTorch | **1.44 s**<br>2.59 s<br>11.1 s | **220 MiB**<br>278 MiB<br>808 MiB | **7**<br>4<br>1 | **1.0 s**<br>1.7 s<br>8.5 s |
| Galaxy S25 | 16-bit, BF16 | Multimodal.cpp<br>audio.cpp<br>PyTorch | 18.4 s<br>20.4 s<br>**4.50 s** | **225 MiB**<br>276 MiB<br>807 MiB | 0<br>0<br>**2** | 11.2 s<br>11.9 s<br>**5.8 s** |
| Galaxy S25 | 8-bit | Multimodal.cpp<br>audio.cpp<br>PyTorch | **1.12 s**<br>1.99 s<br>1.46 s | **146 MiB**<br>198 MiB<br>1.10 GiB | 9<br>6<br>9 | **0.9 s**<br>1.4 s<br>3.9 s |
| iPhone 17 Pro | 32-bit | Multimodal.cpp<br>audio.cpp<br>Original ONNX app | **130 ms**<br>172 ms<br>1.27 s | 409 MiB<br>**386 MiB**<br>572 MiB | – | **1.9 s**<br>2.1 s<br>2.9 s |
| iPhone 17 Pro | 16-bit, F16 | Multimodal.cpp<br>audio.cpp<br>Original ONNX app | 127 ms<br>171 ms<br>**89.9 ms** | **248 MiB**<br>255 MiB<br>3.30 GiB | **40**<br>29<br>– | **1.8 s**<br>2.0 s<br>– |
| iPhone 17 Pro | 16-bit, BF16 | Multimodal.cpp<br>audio.cpp | **158 ms**<br>198 ms | **246 MiB**<br>255 MiB | **30**<br>20 | 2.4 s<br>2.4 s |
| iPhone 17 Pro | 8-bit | Multimodal.cpp<br>audio.cpp | **129 ms**<br>174 ms | 171 MiB<br>173 MiB | **30**<br>24 | **2.4 s**<br>2.4 s |
| Apple M6 Mac CPU | 32-bit | Multimodal.cpp<br>audio.cpp<br>PyTorch | 177 ms<br>965 ms<br>**172 ms** | 455 MiB<br>458 MiB<br>677 MiB | – | **2.4 s**<br>6.5 s<br>3.5 s |
| Apple M6 Mac CPU | 16-bit, F16 | Multimodal.cpp<br>audio.cpp<br>PyTorch | **470 ms**<br>637 ms<br>2.38 s | **282 MiB**<br>319 MiB<br>483 MiB | – | **2.9 s**<br>6.3 s<br>5.5 s |
| Apple M6 Mac CPU | 8-bit | Multimodal.cpp<br>audio.cpp | **338 ms**<br>533 ms | **210 MiB**<br>239 MiB | – | **2.5 s**<br>6.1 s |
| Apple M6 Mac GPU | 32-bit | Multimodal.cpp<br>audio.cpp<br>PyTorch | **50.5 ms**<br>72.7 ms<br>144 ms | 421 MiB<br>**400 MiB**<br>1.83 GiB | – | **2.3 s**<br>5.6 s<br>3.2 s |
| Apple M6 Mac GPU | 16-bit, F16 | Multimodal.cpp<br>audio.cpp<br>PyTorch | **48.2 ms**<br>71.0 ms<br>96.0 ms | 267 MiB<br>263 MiB<br>1.83 GiB | – | **2.3 s**<br>5.6 s<br>3.2 s |
| Apple M6 Mac GPU | 16-bit, BF16 | Multimodal.cpp<br>audio.cpp<br>PyTorch | **48.5 ms**<br>72.5 ms<br>96.2 ms | 267 MiB<br>264 MiB<br>1.82 GiB | – | **2.4 s**<br>5.6 s<br>3.1 s |
| Apple M6 Mac GPU | 8-bit | Multimodal.cpp<br>audio.cpp | **48.0 ms**<br>71.6 ms | 191 MiB<br>**180 MiB** | – | **2.2 s**<br>5.6 s |
