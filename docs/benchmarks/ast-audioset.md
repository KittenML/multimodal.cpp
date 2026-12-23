# AST AudioSet benchmarks

[All benchmarks](../benchmarks.md) · [How we measured](../benchmarks.md#how-we-measured) · [Run this model](../models/ast.md)

![Results of AST AudioSet on each device, for every engine](ast-audioset.png)

## All results

| Device | Setup | Engine | Time to finish | Peak memory | Real-time users |
|---|---|---|---|---|---|
| EPYC 9V74 CPU | 32-bit | Multimodal.cpp<br>audio.cpp<br>PyTorch | **381 ms**<br>1.48 s<br>402 ms | **388 MiB**<br>431 MiB<br>836 MiB | **27**<br>7<br>25 |
| NVIDIA RTX 4090 | 32-bit | Multimodal.cpp<br>audio.cpp<br>PyTorch | 16.0 ms<br>18.6 ms<br>**15.2 ms** | **801 MiB**<br>861 MiB<br>905 MiB | 788+<br>593+<br>1031+ |
