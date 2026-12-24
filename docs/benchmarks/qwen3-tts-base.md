# Qwen3-TTS Base benchmarks

[All benchmarks](../benchmarks.md) · [How we measured](../benchmarks.md#how-we-measured) · [Run this model](../models/qwen3-tts.md)

![Results of Qwen3-TTS Base on each device, for every engine](qwen3-tts-base.png)

## All results

| Device | Setup | Engine | Time to finish | Peak memory | Real-time users |
|---|---|---|---|---|---|
| NVIDIA RTX 4090 | 32-bit | Multimodal.cpp<br>audio.cpp | – | 3.98 GiB<br>**3.60 GiB** | – |
| NVIDIA RTX 4090 | 16-bit | Multimodal.cpp<br>audio.cpp<br>PyTorch | 844 ms<br>**749 ms**<br>8.63 s | **2.48 GiB**<br>2.95 GiB<br>3.33 GiB | 3<br>**4**<br>0 |
| Apple M6 Mac CPU | 32-bit | Multimodal.cpp<br>audio.cpp<br>PyTorch | **1.56 s**<br>4.79 s<br>3.50 s | **5.11 GiB**<br>7.60 GiB<br>7.38 GiB | **1+**<br>0<br>0 |
