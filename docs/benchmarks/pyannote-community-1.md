# pyannote Community-1 benchmarks

[All benchmarks](../benchmarks.md) · [How we measured](../benchmarks.md#how-we-measured) · [Run this model](../models/pyannote.md)

![Results of pyannote Community-1 on each device, for every engine](pyannote-community-1.png)

## All results

| Device | Setup | Engine | Time to finish | RTF | Peak memory | Real-time users |
|---|---|---|---|---|---|---|
| x86-64 CPU | 32-bit | Multimodal.cpp<br>PyTorch | **8.75 s**<br>93.8 s | 0.048<br>0.50 | – | – |
| x86-64 CPU | 16-bit, F16 | Multimodal.cpp | 9.11 s | 0.048 | – | – |
| x86-64 CPU | 16-bit, BF16 | Multimodal.cpp | 8.73 s | 0.048 | – | – |
| NVIDIA RTX A5000 | 32-bit | Multimodal.cpp<br>PyTorch | **10.7 s**<br>19.4 s | 0.010<br>0.019 | – | – |
| NVIDIA RTX A5000 | 16-bit, F16 | Multimodal.cpp | 9.76 s | 0.0095 | – | – |
| NVIDIA RTX A5000 | 16-bit, BF16 | Multimodal.cpp | 9.71 s | 0.0093 | – | – |
