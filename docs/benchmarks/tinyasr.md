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
| iPhone 17 Pro | 32-bit, footprint / resident | Multimodal.cpp | 311 ms | 388 / 385 MiB | – |
| iPhone 17 Pro | 32-bit, streaming, footprint / resident | Multimodal.cpp | 5.19 s | 392 / 394 MiB | – |
| iPhone 17 Pro | 32-bit, CPU, footprint / resident | Multimodal.cpp | 428 ms | 359 / 361 MiB | – |
| iPhone 17 Pro | 32-bit, CPU, streaming, footprint / resident | Multimodal.cpp | 7.09 s | 357 / 364 MiB | – |
| iPhone 17 Pro | 16-bit, BF16, footprint / resident | Multimodal.cpp | 340 ms | 279 / 276 MiB | – |
| iPhone 17 Pro | 16-bit, BF16, streaming, footprint / resident | Multimodal.cpp | 5.45 s | 280 / 277 MiB | – |
| iPhone 17 Pro | 16-bit, F16, footprint / resident | Multimodal.cpp | 338 ms | 280 / 276 MiB | – |
| iPhone 17 Pro | 16-bit, F16, streaming, footprint / resident | Multimodal.cpp | 4.83 s | 281 / 281 MiB | – |
| iPhone 17 Pro | 16-bit, BF16, CPU, footprint / resident | Multimodal.cpp | 1.98 s | 236 / 243 MiB | – |
| iPhone 17 Pro | 16-bit, BF16, CPU, streaming, footprint / resident | Multimodal.cpp | 13.2 s | 236 / 244 MiB | – |
| iPhone 17 Pro | 16-bit, F16, CPU, footprint / resident | Multimodal.cpp | 2.08 s | 233 / 243 MiB | – |
| iPhone 17 Pro | 16-bit, F16, CPU, streaming, footprint / resident | Multimodal.cpp | 13.3 s | 234 / 241 MiB | – |
| iPhone 17 Pro | 8-bit, footprint / resident | Multimodal.cpp | 355 ms | 228 / 225 MiB | – |
| iPhone 17 Pro | 8-bit, streaming, footprint / resident | Multimodal.cpp | 5.33 s | 229 / 226 MiB | – |
| iPhone 17 Pro | 8-bit, CPU, footprint / resident | Multimodal.cpp | 1.12 s | 185 / 192 MiB | – |
| iPhone 17 Pro | 8-bit, CPU, streaming, footprint / resident | Multimodal.cpp | 9.82 s | 184 / 198 MiB | – |
| iPhone 17 Pro | 4-bit, footprint / resident | Multimodal.cpp<br>Original Rust app | **442 ms**<br>785 ms | **180 / 176 MiB**<br>193 / 215 MiB | – |
| iPhone 17 Pro | 4-bit, streaming, footprint / resident | Multimodal.cpp<br>Original Rust app | **3.98 s**<br>6.38 s | **179 / 176 MiB**<br>189 / 243 MiB | – |
| iPhone 17 Pro | 4-bit, Q4_K, footprint / resident | Multimodal.cpp | 471 ms | 214 / 211 MiB | – |
| iPhone 17 Pro | 4-bit, Q4_K, streaming, footprint / resident | Multimodal.cpp | 5.38 s | 215 / 212 MiB | – |
| iPhone 17 Pro | 4-bit, CPU, footprint / resident | Multimodal.cpp<br>Original Rust app | 863 ms<br>**785 ms** | **128 / 136 MiB**<br>193 / 215 MiB | – |
| iPhone 17 Pro | 4-bit, CPU, streaming, footprint / resident | Multimodal.cpp<br>Original Rust app | 6.86 s<br>**6.38 s** | **127 / 135 MiB**<br>189 / 243 MiB | – |
| iPhone 17 Pro | 4-bit, Q4_K, CPU, footprint / resident | Multimodal.cpp | 1.92 s | 170 / 180 MiB | – |
| iPhone 17 Pro | 4-bit, Q4_K, CPU, streaming, footprint / resident | Multimodal.cpp | 10.7 s | 170 / 178 MiB | – |
| Apple M6 Mac CPU | 32-bit, footprint / resident | Multimodal.cpp | 313 ms | 341 / 346 MiB | 150 |
| Apple M6 Mac CPU | 32-bit, streaming, footprint / resident | Multimodal.cpp | 4.62 s | 342 / 347 MiB | – |
| Apple M6 Mac CPU | 16-bit, BF16, footprint / resident | Multimodal.cpp | 948 ms | 219 / 224 MiB | 150 |
| Apple M6 Mac CPU | 16-bit, BF16, streaming, footprint / resident | Multimodal.cpp | 9.07 s | 221 / 226 MiB | – |
| Apple M6 Mac CPU | 16-bit, F16, footprint / resident | Multimodal.cpp | 933 ms | 221 / 226 MiB | 150 |
| Apple M6 Mac CPU | 16-bit, F16, streaming, footprint / resident | Multimodal.cpp | 9.15 s | 220 / 225 MiB | – |
| Apple M6 Mac CPU | 8-bit, footprint / resident | Multimodal.cpp | 626 ms | 172 / 177 MiB | 206 |
| Apple M6 Mac CPU | 8-bit, streaming, footprint / resident | Multimodal.cpp | 7.67 s | 171 / 176 MiB | – |
| Apple M6 Mac CPU | 4-bit, footprint / resident | Multimodal.cpp<br>Original Rust app | 700 ms<br>**679 ms** | **116 / 121 MiB**<br>211 / 212 MiB | 312<br>**375** |
| Apple M6 Mac CPU | 4-bit, streaming, footprint / resident | Multimodal.cpp<br>Original Rust app | 5.09 s<br>**4.83 s** | **113 / 118 MiB**<br>257 / 258 MiB | – |
| Apple M6 Mac CPU | 4-bit, Q4_K, footprint / resident | Multimodal.cpp | 1.31 s | 159 / 164 MiB | 168 |
| Apple M6 Mac CPU | 4-bit, Q4_K, streaming, footprint / resident | Multimodal.cpp | 8.09 s | 157 / 162 MiB | – |
| Apple M6 Mac GPU | 32-bit, footprint / resident | Multimodal.cpp | 215 ms | 401 / 386 MiB | 375 |
| Apple M6 Mac GPU | 32-bit, streaming, footprint / resident | Multimodal.cpp | 3.56 s | 406 / 392 MiB | – |
| Apple M6 Mac GPU | 16-bit, BF16, footprint / resident | Multimodal.cpp | 259 ms | 292 / 277 MiB | 405 |
| Apple M6 Mac GPU | 16-bit, BF16, streaming, footprint / resident | Multimodal.cpp | 3.48 s | 296 / 281 MiB | – |
| Apple M6 Mac GPU | 16-bit, F16, footprint / resident | Multimodal.cpp | 251 ms | 292 / 278 MiB | 405 |
| Apple M6 Mac GPU | 16-bit, F16, streaming, footprint / resident | Multimodal.cpp | 3.47 s | 296 / 281 MiB | – |
| Apple M6 Mac GPU | 8-bit, footprint / resident | Multimodal.cpp | 260 ms | 241 / 227 MiB | 405 |
| Apple M6 Mac GPU | 8-bit, streaming, footprint / resident | Multimodal.cpp | 3.46 s | 245 / 230 MiB | – |
| Apple M6 Mac GPU | 4-bit, footprint / resident | Multimodal.cpp | 292 ms | 208 / 194 MiB | 375 |
| Apple M6 Mac GPU | 4-bit, streaming, footprint / resident | Multimodal.cpp | 2.35 s | 194 / 178 MiB | – |
| Apple M6 Mac GPU | 4-bit, Q4_K, footprint / resident | Multimodal.cpp | 300 ms | 227 / 213 MiB | 390 |
| Apple M6 Mac GPU | 4-bit, Q4_K, streaming, footprint / resident | Multimodal.cpp | 3.54 s | 231 / 216 MiB | – |
