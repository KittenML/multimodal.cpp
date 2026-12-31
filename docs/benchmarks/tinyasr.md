# TinyASR benchmarks

[All benchmarks](../benchmarks.md) · [How we measured](../benchmarks.md#how-we-measured) · [Run this model](../models/tinyasr.md)

![Results of TinyASR on each device, for every engine](tinyasr.png)

## All results

| Device | Setup | Engine | Time to finish | Peak memory | Real-time users |
|---|---|---|---|---|---|
| EPYC 9474F CPU | 32-bit | Multimodal.cpp | 1.24 s | 514 MiB | 500 |
| EPYC 9474F CPU | 32-bit, streaming | Multimodal.cpp | 11.3 s | 514 MiB | – |
| EPYC 9474F CPU | 16-bit, BF16 | Multimodal.cpp | 975 ms | 287 MiB | 593 |
| EPYC 9474F CPU | 16-bit, BF16, streaming | Multimodal.cpp | 9.96 s | 287 MiB | – |
| EPYC 9474F CPU | 16-bit, F16 | Multimodal.cpp | 1.25 s | 287 MiB | 484 |
| EPYC 9474F CPU | 16-bit, F16, streaming | Multimodal.cpp | 11.0 s | 287 MiB | – |
| EPYC 9474F CPU | 8-bit | Multimodal.cpp | 1.09 s | 213 MiB | 562 |
| EPYC 9474F CPU | 8-bit, streaming | Multimodal.cpp | 10.3 s | 211 MiB | – |
| EPYC 9474F CPU | 4-bit | Multimodal.cpp<br>Original Rust app | 1.07 s<br>1.06 s | 158 MiB<br>**118 MiB** | **937**<br>718 |
| EPYC 9474F CPU | 4-bit, streaming | Multimodal.cpp<br>Original Rust app | 7.50 s<br>**7.31 s** | 156 MiB<br>**111 MiB** | – |
| EPYC 9474F CPU | 4-bit, Q4_K | Multimodal.cpp | 1.79 s | 193 MiB | 577 |
| EPYC 9474F CPU | 4-bit, Q4_K, streaming | Multimodal.cpp | 9.79 s | 191 MiB | – |
| GB10 ARM CPU | 32-bit | Multimodal.cpp | 1.57 s | 513 MiB | 152 |
| GB10 ARM CPU | 32-bit, streaming | Multimodal.cpp | 11.4 s | 513 MiB | – |
| GB10 ARM CPU | 16-bit, BF16 | Multimodal.cpp | 1.23 s | 286 MiB | 240 |
| GB10 ARM CPU | 16-bit, BF16, streaming | Multimodal.cpp | 8.36 s | 286 MiB | – |
| GB10 ARM CPU | 16-bit, F16 | Multimodal.cpp | 1.76 s | 286 MiB | 168 |
| GB10 ARM CPU | 16-bit, F16, streaming | Multimodal.cpp | 12.0 s | 286 MiB | – |
| GB10 ARM CPU | 8-bit | Multimodal.cpp | 1.16 s | 212 MiB | 216 |
| GB10 ARM CPU | 8-bit, streaming | Multimodal.cpp | 10.1 s | 211 MiB | – |
| GB10 ARM CPU | 4-bit | Multimodal.cpp<br>Original Rust app | 875 ms<br>**632 ms** | 152 MiB<br>**118 MiB** | 448<br>**496** |
| GB10 ARM CPU | 4-bit, streaming | Multimodal.cpp<br>Original Rust app | 6.17 s<br>**4.72 s** | 150 MiB<br>**117 MiB** | – |
| GB10 ARM CPU | 4-bit, Q4_K | Multimodal.cpp | 2.13 s | 192 MiB | 184 |
| GB10 ARM CPU | 4-bit, Q4_K, streaming | Multimodal.cpp | 10.3 s | 190 MiB | – |
| NVIDIA RTX 4090 | 32-bit | Multimodal.cpp | 252 ms | 783 MiB | 500 |
| NVIDIA RTX 4090 | 32-bit, streaming | Multimodal.cpp | 4.40 s | 805 MiB | – |
| NVIDIA RTX 4090 | 16-bit, BF16 | Multimodal.cpp | 256 ms | 693 MiB | 437 |
| NVIDIA RTX 4090 | 16-bit, BF16, streaming | Multimodal.cpp | 4.12 s | 711 MiB | – |
| NVIDIA RTX 4090 | 16-bit, F16 | Multimodal.cpp | 260 ms | 695 MiB | 484 |
| NVIDIA RTX 4090 | 16-bit, F16, streaming | Multimodal.cpp | 4.15 s | 715 MiB | – |
| NVIDIA RTX 4090 | 8-bit | Multimodal.cpp | 246 ms | 645 MiB | 562 |
| NVIDIA RTX 4090 | 8-bit, streaming | Multimodal.cpp | 3.97 s | 663 MiB | – |
| NVIDIA RTX 4090 | 4-bit | Multimodal.cpp | 250 ms | 611 MiB | 500 |
| NVIDIA RTX 4090 | 4-bit, streaming | Multimodal.cpp | 2.87 s | 631 MiB | – |
| NVIDIA RTX 4090 | 4-bit, Q4_K | Multimodal.cpp | 314 ms | 631 MiB | 484 |
| NVIDIA RTX 4090 | 4-bit, Q4_K, streaming | Multimodal.cpp | 3.97 s | 649 MiB | – |
| NVIDIA RTX 3060 | 32-bit | Multimodal.cpp | 677 ms | 470 MiB | 143 |
| NVIDIA RTX 3060 | 32-bit, streaming | Multimodal.cpp | 9.24 s | 492 MiB | – |
| NVIDIA RTX 3060 | 16-bit, BF16 | Multimodal.cpp | 806 ms | 380 MiB | 143 |
| NVIDIA RTX 3060 | 16-bit, BF16, streaming | Multimodal.cpp | 9.16 s | 398 MiB | – |
| NVIDIA RTX 3060 | 16-bit, F16 | Multimodal.cpp | 739 ms | 382 MiB | 150 |
| NVIDIA RTX 3060 | 16-bit, F16, streaming | Multimodal.cpp | 9.83 s | 402 MiB | – |
| NVIDIA RTX 3060 | 8-bit | Multimodal.cpp | 670 ms | 324 MiB | 150 |
| NVIDIA RTX 3060 | 8-bit, streaming | Multimodal.cpp | 9.02 s | 346 MiB | – |
| NVIDIA RTX 3060 | 4-bit | Multimodal.cpp | 756 ms | 298 MiB | 143 |
| NVIDIA RTX 3060 | 4-bit, streaming | Multimodal.cpp | 8.49 s | 318 MiB | – |
| NVIDIA RTX 3060 | 4-bit, Q4_K | Multimodal.cpp | 862 ms | 312 MiB | 150 |
| NVIDIA RTX 3060 | 4-bit, Q4_K, streaming | Multimodal.cpp | 9.28 s | 332 MiB | – |
| AMD Radeon RX 7900 XTX | 32-bit | Multimodal.cpp | 357 ms | 542 MiB | 360 |
| AMD Radeon RX 7900 XTX | 32-bit, streaming | Multimodal.cpp | 6.46 s | 539 MiB | – |
| AMD Radeon RX 7900 XTX | 16-bit, BF16 | Multimodal.cpp | 324 ms | 503 MiB | 400 |
| AMD Radeon RX 7900 XTX | 16-bit, BF16, streaming | Multimodal.cpp | 6.28 s | 530 MiB | – |
| AMD Radeon RX 7900 XTX | 16-bit, F16 | Multimodal.cpp | 327 ms | 500 MiB | 400 |
| AMD Radeon RX 7900 XTX | 16-bit, F16, streaming | Multimodal.cpp | 6.40 s | 526 MiB | – |
| AMD Radeon RX 7900 XTX | 8-bit | Multimodal.cpp | 346 ms | 453 MiB | 400 |
| AMD Radeon RX 7900 XTX | 8-bit, streaming | Multimodal.cpp | 6.06 s | 473 MiB | – |
| AMD Radeon RX 7900 XTX | 4-bit | Multimodal.cpp | 364 ms | 391 MiB | 370 |
| AMD Radeon RX 7900 XTX | 4-bit, streaming | Multimodal.cpp | 5.73 s | 389 MiB | – |
| AMD Radeon RX 7900 XTX | 4-bit, Q4_K | Multimodal.cpp | 421 ms | 441 MiB | 370 |
| AMD Radeon RX 7900 XTX | 4-bit, Q4_K, streaming | Multimodal.cpp | 6.65 s | 460 MiB | – |
| Galaxy S25 | 32-bit | Multimodal.cpp | 1.35 s | 526 MiB | – |
| Galaxy S25 | 32-bit, streaming | Multimodal.cpp | 11.7 s | 526 MiB | – |
| Galaxy S25 | 16-bit, BF16 | Multimodal.cpp | 2.20 s | 289 MiB | – |
| Galaxy S25 | 16-bit, BF16, streaming | Multimodal.cpp | 14.6 s | 289 MiB | – |
| Galaxy S25 | 16-bit, F16 | Multimodal.cpp | 1.49 s | 289 MiB | – |
| Galaxy S25 | 16-bit, F16, streaming | Multimodal.cpp | 13.2 s | 289 MiB | – |
| Galaxy S25 | 8-bit | Multimodal.cpp | 1.30 s | 200 MiB | – |
| Galaxy S25 | 8-bit, streaming | Multimodal.cpp | 11.2 s | 203 MiB | – |
| Galaxy S25 | 4-bit | Multimodal.cpp<br>Original Rust app | 1.22 s<br>**832 ms** | 149 MiB<br>**124 MiB** | – |
| Galaxy S25 | 4-bit, streaming | Multimodal.cpp<br>Original Rust app | 9.61 s<br>**8.25 s** | 151 MiB<br>**122 MiB** | – |
| Galaxy S25 | 4-bit, Q4_K | Multimodal.cpp | 3.28 s | 189 MiB | – |
| Galaxy S25 | 4-bit, Q4_K, streaming | Multimodal.cpp | 11.8 s | 191 MiB | – |
| iPhone 17 Pro | 32-bit | Multimodal.cpp | 342 ms | 560 MiB | – |
| iPhone 17 Pro | 32-bit, streaming | Multimodal.cpp | 5.88 s | 563 MiB | – |
| iPhone 17 Pro | 32-bit, CPU | Multimodal.cpp | 2.05 s | 550 MiB | – |
| iPhone 17 Pro | 32-bit, CPU, streaming | Multimodal.cpp | 13.2 s | 549 MiB | – |
| iPhone 17 Pro | 16-bit, BF16 | Multimodal.cpp | 424 ms | 371 MiB | – |
| iPhone 17 Pro | 16-bit, BF16, streaming | Multimodal.cpp | 5.74 s | 372 MiB | – |
| iPhone 17 Pro | 16-bit, F16 | Multimodal.cpp | 426 ms | 371 MiB | – |
| iPhone 17 Pro | 16-bit, F16, streaming | Multimodal.cpp | 5.54 s | 372 MiB | – |
| iPhone 17 Pro | 16-bit, BF16, CPU | Multimodal.cpp | 2.07 s | 366 MiB | – |
| iPhone 17 Pro | 16-bit, BF16, CPU, streaming | Multimodal.cpp | 13.1 s | 363 MiB | – |
| iPhone 17 Pro | 16-bit, F16, CPU | Multimodal.cpp | 2.17 s | 366 MiB | – |
| iPhone 17 Pro | 16-bit, F16, CPU, streaming | Multimodal.cpp | 13.3 s | 363 MiB | – |
| iPhone 17 Pro | 8-bit | Multimodal.cpp | 345 ms | 270 MiB | – |
| iPhone 17 Pro | 8-bit, streaming | Multimodal.cpp | 5.52 s | 272 MiB | – |
| iPhone 17 Pro | 8-bit, CPU | Multimodal.cpp | 1.24 s | 267 MiB | – |
| iPhone 17 Pro | 8-bit, CPU, streaming | Multimodal.cpp | 10.1 s | 264 MiB | – |
| iPhone 17 Pro | 4-bit | Multimodal.cpp<br>Original Rust app | **550 ms**<br>726 ms | **197 MiB**<br>227 MiB | – |
| iPhone 17 Pro | 4-bit, streaming | Multimodal.cpp<br>Original Rust app | **3.84 s**<br>6.26 s | **196 MiB**<br>241 MiB | – |
| iPhone 17 Pro | 4-bit, Q4_K | Multimodal.cpp | 637 ms | 240 MiB | – |
| iPhone 17 Pro | 4-bit, Q4_K, streaming | Multimodal.cpp | 5.50 s | 241 MiB | – |
| iPhone 17 Pro | 4-bit, CPU | Multimodal.cpp<br>Original Rust app | 1.01 s<br>**726 ms** | **187 MiB**<br>227 MiB | – |
| iPhone 17 Pro | 4-bit, CPU, streaming | Multimodal.cpp<br>Original Rust app | 7.68 s<br>**6.26 s** | **185 MiB**<br>241 MiB | – |
| iPhone 17 Pro | 4-bit, Q4_K, CPU | Multimodal.cpp | 2.12 s | 236 MiB | – |
| iPhone 17 Pro | 4-bit, Q4_K, CPU, streaming | Multimodal.cpp | 10.7 s | 233 MiB | – |
| Apple M6 Mac CPU | 32-bit | Multimodal.cpp | 911 ms | 576 MiB | 150 |
| Apple M6 Mac CPU | 32-bit, streaming | Multimodal.cpp | 8.99 s | 572 MiB | – |
| Apple M6 Mac CPU | 16-bit, BF16 | Multimodal.cpp | 998 ms | 354 MiB | 150 |
| Apple M6 Mac CPU | 16-bit, BF16, streaming | Multimodal.cpp | 9.44 s | 352 MiB | – |
| Apple M6 Mac CPU | 16-bit, F16 | Multimodal.cpp | 984 ms | 354 MiB | 150 |
| Apple M6 Mac CPU | 16-bit, F16, streaming | Multimodal.cpp | 9.22 s | 352 MiB | – |
| Apple M6 Mac CPU | 8-bit | Multimodal.cpp | 682 ms | 252 MiB | 206 |
| Apple M6 Mac CPU | 8-bit, streaming | Multimodal.cpp | 8.03 s | 252 MiB | – |
| Apple M6 Mac CPU | 4-bit | Multimodal.cpp<br>Original Rust app | 849 ms<br>**660 ms** | **174 MiB**<br>209 MiB | 312<br>**375** |
| Apple M6 Mac CPU | 4-bit, streaming | Multimodal.cpp<br>Original Rust app | 6.05 s<br>**4.83 s** | **175 MiB**<br>258 MiB | – |
| Apple M6 Mac CPU | 4-bit, Q4_K | Multimodal.cpp | 1.42 s | 222 MiB | 168 |
| Apple M6 Mac CPU | 4-bit, Q4_K, streaming | Multimodal.cpp | 8.49 s | 222 MiB | – |
| Apple M6 Mac GPU | 32-bit | Multimodal.cpp | 210 ms | 585 MiB | 375 |
| Apple M6 Mac GPU | 32-bit, streaming | Multimodal.cpp | 3.51 s | 590 MiB | – |
| Apple M6 Mac GPU | 16-bit, BF16 | Multimodal.cpp | 294 ms | 376 MiB | 405 |
| Apple M6 Mac GPU | 16-bit, BF16, streaming | Multimodal.cpp | 3.52 s | 380 MiB | – |
| Apple M6 Mac GPU | 16-bit, F16 | Multimodal.cpp | 293 ms | 376 MiB | 405 |
| Apple M6 Mac GPU | 16-bit, F16, streaming | Multimodal.cpp | 3.48 s | 380 MiB | – |
| Apple M6 Mac GPU | 8-bit | Multimodal.cpp | 252 ms | 276 MiB | 405 |
| Apple M6 Mac GPU | 8-bit, streaming | Multimodal.cpp | 3.46 s | 278 MiB | – |
| Apple M6 Mac GPU | 4-bit | Multimodal.cpp | 350 ms | 206 MiB | 375 |
| Apple M6 Mac GPU | 4-bit, streaming | Multimodal.cpp | 2.34 s | 203 MiB | – |
| Apple M6 Mac GPU | 4-bit, Q4_K | Multimodal.cpp | 396 ms | 246 MiB | 390 |
| Apple M6 Mac GPU | 4-bit, Q4_K, streaming | Multimodal.cpp | 3.57 s | 249 MiB | – |
