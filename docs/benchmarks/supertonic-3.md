# Supertonic 3 benchmarks

[All benchmarks](../benchmarks.md) · [How we measured](../benchmarks.md#how-we-measured) · [Run this model](../models/supertonic-3.md)

![Supertonic 3 request completion by device and engine](supertonic-3.png)

The workload uses four English inputs, the M1 voice, eight refinement steps and 1.05× speech speed. The measured speech comparisons passed the transcription-based intelligibility check.

| Device | Setup | Engine | Time to finish |
|---|---|---|---|
| NVIDIA L4 | 32-bit | Multimodal.cpp<br>audio.cpp<br>Publisher (ONNX Runtime) | 116 ms<br>**94.6 ms**<br>2.13 s |
| AMD Radeon RX 7900 XTX | 32-bit | Multimodal.cpp<br>audio.cpp | 200 ms<br>**193 ms** |
| Neoverse V1 CPU | 32-bit | Multimodal.cpp<br>audio.cpp<br>Publisher (ONNX Runtime) | 2.56 s<br>3.71 s<br>**2.09 s** |
| Apple M6 Mac CPU | 32-bit | Multimodal.cpp<br>Publisher (ONNX Runtime) | 1.24 s<br>**927 ms** |
| Apple M6 Mac GPU | 32-bit | Multimodal.cpp | 122 ms |
| Google Pixel 10 | 32-bit | Multimodal.cpp | 1.36 s |
| iPhone 16 Pro | 32-bit | Multimodal.cpp | 344 ms |
