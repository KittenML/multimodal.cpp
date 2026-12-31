# Z-Image Turbo image generation

Z-Image Turbo does text to image, image to image and inpainting.

It is [Tongyi-MAI/Z-Image-Turbo](https://huggingface.co/Tongyi-MAI/Z-Image-Turbo) (Apache-2.0).

## Models

| Model | Precisions |
| --- | --- |
| `z-image` | `bf16`, `f16`, `f32`, `q8_0`, `q4_k` |

| Feature | Verified or checked on |
| --- | --- |
| Text to image | NVIDIA GPUs with 24 GB, AMD GPUs with 16 and 24 GB, x86-64 and ARM64 CPUs, an Apple M6 Mac with 16 GB |
| Image to image and inpainting | NVIDIA GPUs, x86-64 and ARM64 CPUs, and the Mac with `q8_0` |

The release packages include it for x86-64 and ARM64 Linux and macOS, Windows (CPU or NVIDIA), and `q4_k` for Android.

## Run it

```sh
multimodal pull z-image
multimodal serve
```

### Text to image

CLI:

```sh
multimodal run z-image 'A red fox in fresh snow at sunrise' --size 1024x1024 --seed 42 -o fox.png
```

HTTP:

```sh
curl -fsS http://127.0.0.1:8000/v1/images/generations \
  -H 'Content-Type: application/json' \
  -d '{"model":"z-image","prompt":"A red fox in fresh snow at sunrise","size":"1024x1024","seed":42}' \
  | jq -er .image_b64 | base64 -d > fox.png
```

For a rough preview of text to image:

- On the local page, select **Show rough preview while generating**.
- Over HTTP, add `"stream":true,"preview":true` to receive a small PNG in `preview_b64` at each step.

## Image to image and inpainting

Give a picture and the model redraws it from part of the way through its schedule, as the publisher's `ZImageImg2ImgPipeline` does. `strength` (0 to 1, default 0.6) says how much of the schedule runs: more strength, more change.

```sh
multimodal run z-image 'A red fox in fresh snow at night, stars' --in image=fox.png --size auto -o night.png
```

With a mask, only the marked part is repainted, as `ZImageInpaintPipeline` does.

- `strength` then defaults to 1.
- The mask has the size of the picture.
- Its transparent pixels are repainted, as in the OpenAI API. A mask without transparency repaints its white pixels, as diffusers does.
- The rest of the picture has been through the model's encoder and decoder. Its pixels differ slightly from the ones you sent, as they do with diffusers.

```sh
multimodal run z-image 'A red fox in fresh snow wearing a green scarf' --in image=fox.png --in mask=mask.png --size auto -o scarf.png
```

Over HTTP, send `image` (and `mask`) to `/v1/images/edits`, base64 in JSON or as files in a form, as the OpenAI SDK does:

```sh
curl -fsS http://127.0.0.1:8000/v1/images/edits \
  -F model=z-image -F prompt='A red fox in fresh snow at night, stars' -F strength=0.6 -F image=@fox.png \
  | jq -er .image_b64 | base64 -d > night.png
```

Output size:

- Over HTTP, a request without a size keeps the picture's shape: its sides rounded down to multiples of 16, scaled down to at most 2048 a side and as many pixels as 2048x1536.
- 2048x1536 needs about 23 GiB of device memory, so give a size on a smaller card or a CPU.
- `multimodal run` makes 1024x1024 unless `--size auto` is given.
- A picture of another shape than the size asked for is cropped around its centre.

## Settings

| Setting | Default | Meaning |
|---|---|---|
| `size`, `width`, `height` | 1024 | 64 to 2048, multiples of 16 |
| `steps` | 9 | denoising steps |
| `seed` | 42 | same seed, same picture (not the same noise as PyTorch); -1 draws one |
| `strength` | 0.6, or 1 with a mask | with a picture: how much of the schedule runs on it |
| `n` (`-n`) | 1 | up to ten pictures of one prompt, each with the next seed |
| `guidance_scale` | 0 | Turbo is distilled for 0; above 0 runs classifier-free guidance |
| `negative_prompt` | empty | used with guidance |
| `cfg_normalization`, `cfg_truncation` | 0, 1 | the publisher's guidance controls; `cfg_normalization` also takes true (1) or false (0) over HTTP |
| `max_sequence_length` | 512 | prompt tokens kept |
| `sigmas` | unset | custom noise levels before the schedule shift |
| `publisher_precision` | false | compute at the precision of the publisher's code (below) |

### Precision

By default, two shortcuts that change rounding are on:

- GeForce RTX 30, 40 and 50 cards add up the transformer's `bf16` and `f16` matrix products in F16 partial sums (FP32 beyond 256 terms), which their tensor cores do twice as fast as FP32 sums. PyTorch and stable-diffusion.cpp sum in FP32.
- `q8_0` and `q4_k` on NVIDIA GPUs, and `q4_k` on CPUs, round the activations to int8 for the quantized matrix products, as stable-diffusion.cpp does. Diffusers keeps them in BF16.

`publisher_precision` turns both off: FP32 sums, and BF16 activations with the quantized weights expanded on the fly. It is slower. Turn it on:

- per request, with `"publisher_precision": true`, or `--set publisher_precision=true` with `multimodal run`,
- as the server's default, with the model option `"publisher_precision": true`.

## Memory

By default the whole model stays on the card. Peak at 1024x1024:

| | `bf16`, `f16` | `q8_0` | `q4_k` |
| --- | --- | --- | --- |
| NVIDIA | 20.0 GiB | 14.6 GiB | 11.7 GiB |
| NVIDIA, `--offload 12GB` | 10.6 GiB | 7.9 GiB | 5.0 GiB |
| Radeon RX 7000 and 9000 with up to 24 GB | 19.8 GiB | 14.4 GiB | 11.7 GiB |
| The same, with offload | 11.5 GiB | 7.0 GiB | 4.6 GiB |
| Other AMD GPUs | 22.1 GiB | 16.6 GiB | 13.9 GiB |
| The same, with offload | 12.9 GiB | 8.7 GiB | |

Image to image and inpainting take 0.6 GiB more on an RX 7900 XTX, with and without offload.

### Smaller text encoder

The text encoder is `bf16` whatever the transformer's precision. `--text-encoder q8_0` or `q4_k` loads a smaller one (`run`, `pull` and `serve`; over HTTP, the `text_encoder` field of a picture request or a download). This is supported but not the optimal path: it is a lower precision, and pictures differ from those of the `bf16` encoder in layout and detail. Use it when `bf16` does not fit.

With the `q4_k` transformer:

| | `bf16` encoder | `q4_k` encoder |
| --- | --- | --- |
| Peak GPU memory, 1024x1024 | 11.7 GiB (NVIDIA, above) | about 7 GiB (RTX 3070, 8 GB) |
| Memory, x86-64 CPU | 13 GiB | about 8 GiB |
| Download | 11.7 GB | 6.5 GB |

With the `q4_k` encoder, an 8 GB card runs it without offload.

### NVIDIA with less memory

A card with less free memory than the model needs runs it too, without any option, and prints one note. The text encoder stays in system memory and passes through the card one layer at a time. Transformer layers that do not fit wait in system memory and are copied in while they run.

- `--offload auto` also turns this on when the weights fit but not with 2 GiB of working memory beside them.
- A size such as `--offload 12GB` caps the GPU memory. A size smaller than a request can do with is exceeded, with a note.
- `--offload none` keeps every weight on the card.
- The pictures are the same.
- F32 layers take turns in shared places instead (6 of 30, up to 15 when more are needed).

With a warm server and `bf16`:

| | 512x512 | 1024x1024 |
| --- | --- | --- |
| RTX 3090, everything on the card | 1.9 s | 7.3 s |
| RTX 3090, `--offload 12GB` | 2.3 s | 7.6 s |
| RTX 3060 12 GB, no option | 5.0 s | 18.5 s |

- The weights cross the PCIe link again and again, so a slower link costs more than these cards' links did.
- The first picture also waits for the weights to reach system memory. On the RTX 3090, a server's first 1024x1024 picture came 9 s after its start with everything on the card, and 17 s after it with `--offload 12GB`.
- System memory grows too: 10.4 GiB of resident memory with `--offload 12GB` and 13.7 GiB with `9GB`, against 1 GiB.

### AMD with less memory

`--offload auto` (with `multimodal serve` or `run`) turns offload on when the model does not fit in the card's free memory. A size such as `--offload 16GB` turns it on when the model does not fit in that size.

- The text encoder then stays in system memory and passes through the card one layer at a time.
- The last layers of the transformer are copied in for each picture. On Radeon RX 7000 and 9000 cards with up to 24 GB, six of its 30 layers take turns in the memory of one instead.
- F32 can use up to 15 shared layers on these cards, depending on the requested size or available memory.
- The pictures are the same.
- It takes system memory: up to 9.6 GiB instead of 1 GiB.

It costs time:

| RX 7900 XTX | 512x512 | 1024x1024 |
| --- | --- | --- |
| No offload | 1.9 s | 7.4 s |
| Offload | 2.6 s | 7.9 s |
| Offload, link at 3.5 GB/s | 8.2 s | 10.1 s |

The weights cross the PCIe link again and again, so a slow link costs more.

### Mac

On a Mac with 16 GB, on Metal:

| Precision | 1024x1024 picture on an Apple M6 | How |
| --- | --- | --- |
| `q8_0` (default there), `q4_k` | about 1.5 minutes | text encoder streamed from the model file (`--offload` is on by itself there) |
| `bf16`, `f16` | about 2 to 3.5 minutes | the transformer's main layers stream from the file too |
| `f32` (a 33 GB download) | about 4 minutes | the same |

On the CPU (`--device cpu`):

- `q8_0` is also the default, about 3.5 minutes for a 512x512 picture.
- `bf16` and `f16` run there too, about 6 minutes for a 512x512 picture, but need about 19 GiB. A 16 GB Mac swaps, and the CLI warns about the memory requirement when a run starts.
- `f32` is not offered on a Mac's CPU. A run there was stopped after 15 seconds, because its download had left only 3.2 GiB of disk free and swap was filling it.

### What a size does

A size decides whether to offload and, on a Mac, whether to stream the transformer's main layers. For F32 on the Radeon cards above, it also guides how many layers take turns. With NVIDIA or AMD offload, the server logs when the part kept on the card exceeds the requested size. The CPU ignores the option.

### On an Android phone

A phone with 16 GB of memory runs `q4_k`, the default there. `q8_0`, `bf16`, `f16` and `f32` ran such a phone out of memory. Pass `--size 512x512` on a phone.

| Phone | Picture | Time | Memory |
| --- | --- | --- | --- |
| Pixel 10 Pro XL | 512x512 | about 9 minutes | 11 GiB |
| Pixel 10 Pro XL | 1024x1024 (the default) | about 41 minutes | 11.4 GiB |
| Galaxy S25, 12 GB, with `--text-encoder q4_k` (on `run`, `pull` and `serve`) | 512x512 | about 9 to 12 minutes | 6 GiB |

```sh
multimodal pull z-image
multimodal run z-image 'A red fox in fresh snow at sunrise' --size 512x512 -o fox.png
```

## Z-Image notes

### Limits

- The server draws one picture at a time; further requests wait their turn for up to 60 seconds.
- LoRA, ControlNet and batches of prompts are not supported.
- 2048x2048 does not fit a 24 GB card: the request fails with "graph does not fit on the device" (the publisher's pipeline with everything on the card runs out of memory there too).
- `bf16` and `f16` do not fit a 16 GB AMD card by default; with `--offload auto` they do.
- On an NVIDIA or AMD GPU with too little free memory for `bf16` (about 21 GB) and enough for `q8_0`, a model named without a precision takes `q8_0`, unless `bf16` is already downloaded, or only `q4_k` is.

### CPU

| CPU | Default | Picture | Time and memory |
| --- | --- | --- | --- |
| 8 cores of an AMD EPYC 9V74 | | 256x256 | about 22 s and 20 GB of RAM (`bf16`), 18 s with `q4_k` |
| ARM64 Linux | `q4_k`, so that it fits a 16 GB machine | 1024x1024, about 54 minutes on 8 Neoverse V3 cores | about 13 GiB (`q8_0` 16 GiB, `bf16` 21 GiB) |
| Windows | | 512x512 | peak resident memory about 25 GiB with `bf16` and `f16`, 24 GiB with `q8_0`, 20 GiB with `q4_k` (the server's peak working set, measured on a 32 GB machine) |

### `f32`

- On Windows, use `--device cpu` for `f32`. The CUDA package includes that CPU runner.
- On a Mac, `f32` runs on Metal by streaming.
- On Linux x86-64, a 24 GB RTX 4090 runs `f32` at 1024x1024 with `--offload auto` or `--offload 16GB`.
- With the Linux x86-64 ROCm package on an RX 7900 XTX, use `--offload auto` for `f32`. Default F32 placement on that card needs more than 24 GB of GPU memory.
