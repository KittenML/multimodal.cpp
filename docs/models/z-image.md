# Z-Image Turbo

Text to image, image to image and inpainting with [Tongyi-MAI/Z-Image-Turbo](https://huggingface.co/Tongyi-MAI/Z-Image-Turbo) (Apache-2.0). Text to image is verified
on NVIDIA GPUs with 24 GB, AMD GPUs with 16 and 24 GB and on x86-64 CPUs, image to image and inpainting on NVIDIA GPUs and
x86-64 CPUs. The release packages include it for x86-64 Linux, and for Windows on the CPU.

## Run it

```sh
multimodal pull z-image
multimodal serve
```

```sh
multimodal run z-image 'A red fox in fresh snow at sunrise' --size 1024x1024 --seed 42 -o fox.png
```

```sh
curl -fsS http://127.0.0.1:8000/v1/images/generations \
  -H 'Content-Type: application/json' \
  -d '{"model":"z-image","prompt":"A red fox in fresh snow at sunrise","size":"1024x1024","seed":42}' \
  | jq -er .image_b64 | base64 -d > fox.png
```

## Image to image and inpainting

Give a picture and the model redraws it from part of the way through its schedule, as the publisher's
`ZImageImg2ImgPipeline` does. `strength` (0 to 1, default 0.6) says how much of the schedule runs: more strength, more
change.

```sh
multimodal run z-image 'A red fox in fresh snow at night, stars' --in image=fox.png --size auto -o night.png
```

With a mask, only the marked part is repainted, as `ZImageInpaintPipeline` does (`strength` then defaults to 1). The mask
has the size of the picture. Its transparent pixels are repainted, as in the OpenAI API; a mask without transparency
repaints its white pixels, as diffusers does. The rest of the picture has been through the model's encoder and decoder,
so its pixels differ slightly from the ones you sent, as they do with diffusers.

```sh
multimodal run z-image 'A red fox in fresh snow wearing a green scarf' --in image=fox.png --in mask=mask.png --size auto -o scarf.png
```

Over HTTP, send `image` (and `mask`) to `/v1/images/edits`, base64 in JSON or as files in a form, as the OpenAI SDK does:

```sh
curl -fsS http://127.0.0.1:8000/v1/images/edits \
  -F model=z-image -F prompt='A red fox in fresh snow at night, stars' -F strength=0.6 -F image=@fox.png \
  | jq -er .image_b64 | base64 -d > night.png
```

Over HTTP a request without a size keeps the picture's shape: its sides rounded down to multiples of 16, scaled down to
at most 2048 a side and as many pixels as 2048x1536. 2048x1536 needs about 23 GiB of device memory, so give a size on a smaller card or a CPU.
`multimodal run` makes 1024x1024 unless `--size auto` is given. A picture of another shape than the size asked for is
cropped around its centre.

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

- GeForce RTX 30, 40 and 50 cards add up the transformer's `bf16` and `f16` matrix products in F16 partial sums (FP32 beyond
  256 terms), which their tensor cores do twice as fast as FP32 sums. PyTorch and stable-diffusion.cpp sum in FP32.
- `q8_0` and `q4_k` on NVIDIA GPUs, and `q4_k` on CPUs, round the activations to int8 for the quantized matrix products,
  as stable-diffusion.cpp does. Diffusers keeps them in BF16.

`publisher_precision` turns both off: FP32 sums, and BF16 activations with the quantized weights expanded on the fly.
It is slower. Send it with a request (`"publisher_precision": true`, or `--set publisher_precision=true` with
`multimodal run`), or make it the server's default with the model option `"publisher_precision": true`.

### Memory

By default the whole model stays on the card. Peak at 1024x1024:

| | `bf16`, `f16` | `q8_0` | `q4_k` |
| --- | --- | --- | --- |
| NVIDIA | 20.0 GiB | 14.6 GiB | 11.7 GiB |
| NVIDIA, with offload | 12.7 GiB | 7.6 GiB | 4.9 GiB |
| Radeon RX 7000 and 9000 with up to 24 GB | 19.8 GiB | 14.4 GiB | 11.7 GiB |
| The same, with offload | 11.5 GiB | 7.0 GiB | 4.6 GiB |
| Other AMD GPUs | 22.1 GiB | 16.6 GiB | 13.9 GiB |
| The same, with offload | 12.9 GiB | 8.7 GiB | |

Image to image and inpainting take 0.6 GiB more on an RX 7900 XTX, with and without offload.

`--offload auto` (with `multimodal serve` or `run`) turns offload on when the model does not fit in the card's free memory; a
size such as `--offload 16GB` turns it on when the model does not fit in that size. The text encoder then stays in system
memory and passes through the card one layer at a time. The last layers of the transformer are copied in for each picture; on
Radeon RX 7000 and 9000 cards with up to 24 GB, six of its 30 layers take turns in the memory of one instead, or up to 15
when the size or the free memory needs it. The pictures are the same. It costs
time. On an RTX 4090 a 1024x1024 picture takes about 3.5 s instead of 3.1 s (512x512: 1.1 s instead of 0.8 s). On an
RX 7900 XTX, BF16 with `--offload 12GB` takes 7.9 s instead of 7.4 s (512x512: 2.8 s instead of 1.9 s). At 3.5 GB/s,
the same offload setting takes 11.2 s (512x512: 9.2 s) because the weights cross the PCIe link at every step. Offload
also uses about 9.6 GiB of system memory instead of 1 GiB on the RX 7900 XTX, and more when more layers take turns.

The size is not a hard limit: when what stays on the card is more than the size, the server says so in its log. On those
Radeon cards a smaller size makes more layers take turns, which saves card memory and costs system memory and time; on other
cards the size decides only whether to offload. On a CPU the option does nothing. On an RX 7900 XTX
with a fast PCIe link (25 GB/s; at 3.5 GB/s `f32` with `auto` takes 20.9 s and 14.8 s):

| | Card | System memory | 1024x1024 | 512x512 |
| --- | --- | --- | --- | --- |
| `f32`, `--offload auto` | 21.2 GiB | 11.2 GiB | 18.8 s | 5.8 s |
| `f32`, `--offload 20GB` | 18.5 GiB | 13.7 GiB | 18.8 s | 7.3 s |
| `f32`, `--offload 16GB` | 15.1 GiB | 17.1 GiB | 19.3 s | 10.4 s |
| `bf16`, `--offload 12GB` | 11.1 GiB | 9.6 GiB | 7.9 s | 2.8 s |
| `bf16`, `--offload 8GB` | 8.5 GiB | 12.3 GiB | 8.3 s | 5.1 s |

## Limits

- The server draws one picture at a time; further requests wait their turn for up to 60 seconds.
- LoRA, ControlNet and batches of prompts are not supported.
- 2048x2048 does not fit a 24 GB card: the request fails with "graph does not fit on the device" (the publisher's
  pipeline with everything on the card runs out of memory there too).
- `bf16` and `f16` do not fit a 16 GB AMD card by default; with `--offload auto` they do.
- On 8 cores of an AMD EPYC 9V74 a 256x256 picture takes about 22 seconds and 20 GB of RAM (`bf16`), 18 seconds with `q4_k`.
- On a Windows CPU a 512x512 picture peaks at about 25 GiB of resident memory with `bf16` and `f16`, 24 GiB with `q8_0` and
  20 GiB with `q4_k` (the server's peak working set, measured on a 32 GB machine).
- Without offload, `f32` needs more than 24 GB of GPU memory. On a Radeon RX 7000 or 9000 card with 24 GB it runs with
  `--offload auto` or a size such as `--offload 16GB`. It also runs on a CPU.
- macOS and Arm Linux packages do not include it yet. Windows packages run it on the CPU only.
