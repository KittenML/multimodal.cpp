# FLUX.3 Image Klein image generation

## Run it

Pull the model, then start [`multimodal serve`](../server.md) in another terminal for the HTTP examples.

```sh
multimodal pull flux
multimodal serve
```

The HTTP examples use `jq` to extract PNGs.

### Text to image

Generate a PNG from a text prompt.

```sh
multimodal run flux 'A red kite over a grassy field' --size 128x128 --steps 4 --seed 42 -o kite.png
```

```sh
curl -fsS http://127.0.0.1:8000/v1/images/generations \
  -H 'Content-Type: application/json' \
  -d '{"model":"flux","prompt":"A red kite over a grassy field","width":128,"height":128,"steps":4,"seed":42}' \
  | jq -er .image_b64 | base64 -d > kite.png
```

### Image editing

Use a text prompt and an existing PNG or JPEG. The CUDA build accepts up to ten ordered references. One over 1024 pixels a side is scaled down, and its edges are cut to multiples of 16.

```sh
multimodal run flux 'Make the kite blue' --size 128x128 --steps 4 --in image=kite.png -o blue-kite.png
```

```bash
jq -n --rawfile ref1 <(base64 < kite.png | tr -d '\n') \
  '{"model":"flux","prompt":"Make the kite blue","width":128,"height":128,"steps":4,"image":$ref1}' \
  | curl -fsS http://127.0.0.1:8000/v1/images/edits \
  -H 'Content-Type: application/json' --data-binary @- \
  | jq -er .image_b64 | base64 -d > blue-kite.png
```

### Layout boxes

The CUDA build accepts boxes with normalized coordinates in `[y_min,x_min,y_max,x_max]` order.

```sh
multimodal run flux 'A grassy field' --size 512x512 --steps 8 --set 'boxes=[{"bbox":[0.1,0.1,0.4,0.4],"desc":"red kite"}]' -o layout.png
```

Windows PowerShell 5.1 drops unescaped quotes inside an argument and splits a value holding escaped quotes at its spaces, so there use:

```powershell
multimodal run flux 'A grassy field' --size 512x512 --steps 8 --set 'boxes=[{\"bbox\":[0.1,0.1,0.4,0.4],\"desc\":\"kite\"}]' -o layout.png
```

```sh
curl -fsS http://127.0.0.1:8000/v1/images/generations \
  -H 'Content-Type: application/json' \
  -d '{"model":"flux","prompt":"A grassy field","width":512,"height":512,"steps":8,"boxes":[{"bbox":[0.1,0.1,0.4,0.4],"desc":"red kite"}]}' \
  | jq -er .image_b64 | base64 -d > layout.png
```

### Generation settings

Set any of these with `--set name=value`, or under the same name in the HTTP request. `size`, `steps` and `seed` also have flags of their own.

| Setting | Values | Default |
| --- | --- | --- |
| `size`, or `width` and `height` | 64 to 1024, multiples of 16; `auto` leaves the size to the model | 512x512 |
| `steps` | 1 to 100 | 16 |
| `seed` | 0 or more; -1 picks one and reports it | 417 |
| `flow_shift` | 0.01 to 20. Higher values spend more of the steps on the layout, lower values on detail | 16 |
| `boxes` | a list of [layout boxes](#layout-boxes) | none |
| `guidance_scale` | 1, the value this distilled model was made for | 1 |

```sh
multimodal run flux 'A red kite over a grassy field' --size 768x512 --steps 8 --seed -1 --set flow_shift=8 -o settings.png
```

```sh
curl -fsS http://127.0.0.1:8000/v1/images/generations \
  -H 'Content-Type: application/json' \
  -d '{"model":"flux","prompt":"A red kite over a grassy field","size":"768x512","steps":8,"seed":-1,"flow_shift":8}' \
  | jq -er .image_b64 | base64 -d > settings.png
```

## Precision and memory

Q8_0 is the default denoiser precision. The text encoder and VAE use BF16; `--text-encoder` asks for a [smaller encoder](#smaller-text-encoder). At 1024×1024, CUDA uses about 10 GB of device memory in Q8_0 and 7.5 GB in Q4_K. ROCm uses about the same, or 7.8 GB and 5.2 GB on Radeon RX 7000 and 9000 cards with up to 24 GB.

On Apple silicon, Metal runs Q8_0 and Q4_K. A 512×512 picture or edit peaked at about 6.5 GB and 4 GB of process footprint, respectively. Mapped weight files add to resident memory, so use a Mac with at least 16 GB. On a 16 GB Mac, editing with a 1024×1024 output runs out of memory in Q8_0. Use Q4_K or a smaller size. A Mac with 16 GB takes Q4_K by itself when no precision is named and Q8_0 is not downloaded. See `multimodal show flux` for other precisions.

When an NVIDIA card has too little memory for a request, part of the denoiser waits in system memory and is copied to the card while it runs. A tested RTX 3060 12 GB ran BF16 at 1024×1024 and a ten-reference Q8_0 edit at 512×512. A tested RTX 3070 8 GB ran Q8_0 at 1024×1024. Lent blocks need system memory, up to about 11 GB of weights in BF16 or 6 GB in Q8_0. The tested pictures matched and lending took longer.

### More memory for faster new prompts

On NVIDIA GPUs, `--offload none` keeps the text encoder on the card. Without it, about 6 GB of weights are copied from system memory for every new prompt.

```sh
multimodal serve --models flux --offload none
```

Give `multimodal run` the same `--offload none` to use this server. Without it, `run` loads a second copy of the model, which can run out of GPU memory.

| BF16, new prompt | Default | `--offload none` |
| --- | --- | --- |
| RTX 4090, 512×512 | 1.42 s | **1.19 s** |
| RTX 4090, 1024×1024 | 4.97 s | **4.77 s** |
| RTX 5090, 512×512 | 0.95 s | **0.85 s** |
| RTX 5090, 1024×1024 | 3.53 s | **3.43 s** |
| Peak GPU memory, 512×512 | **12.1 GiB** | 18.0 GiB |
| Peak GPU memory, 1024×1024 | **14.3 GiB** | 20.1 GiB |
| Peak system memory | 6.8 GiB | **0.8 GiB** |

Times are medians of 10 requests, memory is the higher value of the two cards, and the images are the same. Q8_0 gains 0.08 to 0.21 s and also needs 5.8 GiB more GPU memory.

This is supported, but not the best choice for every server:

- The flag applies to every model the server runs. Use it on a server that runs only FLUX.
- While FLUX is busy, another model may not find enough GPU memory. While it is idle, loading another model may unload it; on an RTX 4090 the next image then took 8.8 s.

On NVIDIA GPUs, `--offload auto` and a size such as `12GB` both keep the default, which copies the text encoder for every new prompt.

### Less graphics memory on AMD

On Radeon RX 7000 and 9000 cards with up to 24 GB, `--offload auto` or a size such as `12GB` also lets six of the denoiser's 28 joint blocks take turns in the memory of one. The images are the same. On an RX 9070 XT at 1024×1024:

| | Default | `--offload auto` |
| --- | --- | --- |
| Peak GPU memory, BF16 | 11.9 GiB | **10.8 GiB** |
| Peak GPU memory, Q8_0 | 7.3 GiB | **6.7 GiB** |
| Peak system memory, BF16 | **6.8 GiB** | 8.2 GiB |
| BF16, new prompt | 7.8 s | 7.8 s |
| BF16, repeated prompt at 512×512 | **1.92 s** | 1.97 s |

With a repeated prompt at 512×512, an RX 7900 XTX needs 2.54 s instead of 2.35 s. The blocks cross the PCIe link at every step. At 3.5 GB/s, that card takes 7.3 s with a repeated prompt at 512×512 and 11.9 s instead of 11.0 s with a new prompt at 1024×1024.

For text-to-image prompt upsampling, configure an upsampler in a [server built from source](../build.md#development-builds).

## Smaller text encoder

The text encoder is `bf16` whatever the denoiser's precision. `--text-encoder q8_0` or `q4_k` loads a smaller one (`run`, `pull` and `serve`; over HTTP, the `text_encoder` field of a picture request or a download). This is supported but not the optimal path: it is a lower precision. With `q8_0` pictures stay close to those of the `bf16` encoder; with `q4_k` details and layout can change. Use it to save system memory and download. FLUX copies the encoder to the GPU a layer at a time, so peak GPU memory stays about the same. With the `q4_k` denoiser on an RTX 3070 8 GB at 1024×1024, peak system memory is 2.4 GiB with the `q4_k` encoder and 3.9 GiB with `q8_0` instead of 6.8, and a first picture takes 21 s and 23 s instead of 26; later prompts take about 18 s with any of the three. On an RTX 3090 a first picture takes 13 s with `q4_k` and 15 s with `q8_0` instead of 19; later ones take 10 s with any of the three. The download with the `q4_k` denoiser is then 6.5 GB or 8.3 GB instead of 11.7.

In a [server you configure yourself](../build.md#development-builds), set `"cpu_repack": true` with a Q4_K or Q4_0 denoiser on ARM CPUs such as phones. It is off by default.
