# Parakeet Ultra benchmarks

[All benchmarks](../benchmarks.md) · [How we measured](../benchmarks.md#how-we-measured) · [Run this model](../models/parakeet.md#parakeet-ultra)

![Parakeet Ultra request time and peak memory by device](parakeet-ultra.png)

## HTTP transcription

100 English clips from LibriSpeech and FLEURS. Real-time factor (RTF) is request time divided by audio duration.
Apple memory is physical footprint / resident memory. GPU memory is device memory. CPU memory is resident memory.

| Device | Precision | Engine | p50 / p95 | RTF | Peak memory |
| --- | --- | --- | --- | --- | --- |
| RTX 5090 | f32 | Multimodal.cpp | 13.2 / 23.8 ms | 0.0018 | 3164 MiB |
| RTX 5090 | f16 | Multimodal.cpp | 14.2 / 23.8 ms | 0.0019 | 1986 MiB |
| RTX 5090 | q8_0 | Multimodal.cpp | 13.8 / 24.1 ms | 0.0019 | 1434 MiB |
| RTX 5090 | q4_k | Multimodal.cpp | 13.4 / 22.2 ms | 0.0017 | 1140 MiB |
| x86-64 CPU, 16 vCPU | f32 | Multimodal.cpp | 198.1 / 462.0 ms | 0.0284 | 2.53 GiB |
| x86-64 CPU, 16 vCPU | f16 | Multimodal.cpp | 254.8 / 589.8 ms | 0.0376 | 1.38 GiB |
| x86-64 CPU, 16 vCPU | bf16 | Multimodal.cpp | 226.1 / 516.4 ms | 0.0325 | 1.43 GiB |
| x86-64 CPU, 16 vCPU | q8_0 | Multimodal.cpp | 210.9 / 510.8 ms | 0.0307 | 0.81 GiB |
| x86-64 CPU, 16 vCPU | q4_k | Multimodal.cpp | 199.3 / 443.4 ms | 0.029 | 0.56 GiB |
| Radeon RX 7900 XTX | f32 | Multimodal.cpp | 90.5 / 191.0 ms | 0.0123 | 2822 MiB |
| Radeon RX 7900 XTX | f16 | Multimodal.cpp | 72.0 / 184.9 ms | 0.0104 | 1635 MiB |
| Radeon RX 7900 XTX | q8_0 | Multimodal.cpp | 76.1 / 196.6 ms | 0.0106 | 1064 MiB |
| Radeon RX 7900 XTX | q4_k | Multimodal.cpp | 82.9 / 172.9 ms | 0.0111 | 788 MiB |

## Linux ARM64

Graviton4 CPU, three HTTP requests on the same recording.

| Precision | Median | RTF |
| --- | --- | --- |
| f32 | 858.9 ms | 0.0789 |
| f16 | 565.1 ms | 0.0522 |
| bf16 | 281.8 ms | 0.0265 |
| q8_0 | 400.1 ms | 0.0372 |
| q4_k | 485.0 ms | 0.0448 |

## Phones

Five English clips, 32.8 seconds total. Android includes the complete command. iPhone times the request sent to the loaded runner.

| Device | Precision | p50 / p95 | RTF |
| --- | --- | --- | --- |
| Galaxy S25 Ultra | f32 | 2.07 / 2.09 s | 0.3051 |
| Galaxy S25 Ultra | f16 | 1.15 / 1.16 s | 0.1742 |
| Galaxy S25 Ultra | bf16 | 1.21 / 1.37 s | 0.1888 |
| Galaxy S25 Ultra | q8_0 | 1.05 / 1.14 s | 0.1586 |
| Galaxy S25 Ultra | q4_k | 1.12 / 1.32 s | 0.1809 |
| iPhone 17 Pro | f32 | 0.14 / 0.16 s | 0.021 |
| iPhone 17 Pro | f16 | 0.10 / 0.14 s | 0.0153 |
| iPhone 17 Pro | bf16 | 0.10 / 0.12 s | 0.0149 |
| iPhone 17 Pro | q8_0 | 0.12 / 0.26 s | 0.0229 |
| iPhone 17 Pro | q4_k | 0.10 / 0.12 s | 0.0149 |

## Windows

Median complete command over five runs on an 11-second clip. The CPU BF16 run shared the machine with a GPU job.

| Precision | L4 CUDA | RTF | x86-64 CPU | RTF |
| --- | --- | --- | --- | --- |
| f32 | 2.72 s | 0.25 | 3.55 s | 0.32 |
| f16 | 1.83 s | 0.17 | 2.46 s | 0.22 |
| bf16 | – | – | 3.42 s | 0.31 |
| q8_0 | 1.52 s | 0.14 | 1.69 s | 0.15 |
| q4_k | 1.30 s | 0.12 | 1.36 s | 0.12 |
