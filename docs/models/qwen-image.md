# Qwen Image 2.1

## Run it

The weights are for non-commercial research and evaluation. On AMD GPUs, when the transformer does not fit on the card, the server keeps as many of its blocks there as the free memory allows and streams the others from system memory. On NVIDIA GPUs, use `--offload auto` for the same when BF16 generation exceeds device memory. Q8_0 and Q4_K do this without the option. The server looks at the free GPU memory when it places the model, and on Linux ROCm does not count what the desktop, a browser or a game uses. If images get slow or the desktop stutters, for example after you start a game, start the server with `--offload 8GB`. On GeForce RTX 30, 40 and 50 cards, streamed BF16 blocks round slightly differently from blocks on the card, so the same seed can give a slightly different picture with `--offload`.

Pull the model, then start [`multimodal serve`](../server.md) in another terminal for the HTTP examples.

```sh
multimodal pull qwen-image-2.1
multimodal serve
```

The HTTP examples use `jq` to extract PNGs.

### Text to image

Generate a PNG from a text prompt.

```sh
multimodal run qwen-image-2.1 'A red kite over a grassy field' --size 128x128 --steps 4 --seed 42 -o kite.png
```

```sh
curl -fsS http://127.0.0.1:8000/v1/images/generations \
  -H 'Content-Type: application/json' \
  -d '{"model":"qwen-image-2.1","prompt":"A red kite over a grassy field","size":"128x128","steps":4,"seed":42}' \
  | jq -er .image_b64 | base64 -d > kite.png
```

### Image editing

Use an RGBA PNG and describe the change. The server accepts ordered references. CUDA edits missed the pixel tolerance in testing.

The starting noise of an edit comes from the seed and the pixels of the references. The same request gives the same picture; a reference that differs by one pixel gives a different one.

```sh
multimodal run qwen-image-2.1 'Make the kite blue and keep the sky as it is' --size 256x256 --set output_resolution=256 --in image=kite.png -o blue-kite.png
```

```bash
jq -n --rawfile ref1 <(base64 < kite.png | tr -d '\n') \
  '{"model":"qwen-image-2.1","prompt":"Make the kite blue and keep the sky as it is","size":"256x256","output_resolution":256,"image":$ref1}' \
  | curl -fsS http://127.0.0.1:8000/v1/images/edits \
  -H 'Content-Type: application/json' --data-binary @- \
  | jq -er .image_b64 | base64 -d > blue-kite.png
```

### Transparency

The Linux CPU image server writes PNGs with an alpha channel. Ask for a transparent background in the prompt.

```sh
multimodal run qwen-image-2.1 'A red kite on a transparent background' --size 128x128 --steps 4 --seed 42 -o transparent.png
```

```sh
curl -fsS http://127.0.0.1:8000/v1/images/generations \
  -H 'Content-Type: application/json' \
  -d '{"model":"qwen-image-2.1","prompt":"A red kite on a transparent background","size":"128x128","steps":4,"seed":42}' \
  | jq -er .image_b64 | base64 -d > transparent.png
```

### Generation settings

Set any of these with `--set name=value`, or under the same name in the HTTP request. `size`, `steps` and `seed` also have flags of their own.

| Setting | Values | Default |
| --- | --- | --- |
| `size`, or `width` and `height` | 32 to 1024, multiples of 32. `auto` gives an edit the shape of its last reference | 512x512; an edit over HTTP: `auto` |
| `output_resolution` | 32 to 1024, at least 256 for edits. Scales the references of an edit. Without a size, it also sets the size of the picture and must be a multiple of 32 | 1024 |
| `steps` | 1 to 100 | 12 |
| `seed` | 0 or more; -1 picks one and reports it | 417 |
| `negative_prompt` | text | none |
| `guidance_scale` | above 0, up to 100. Works together with a negative prompt | 1 |
| `sigmas` | your own noise schedule: 1 to 100 numbers from 1 down to above 0. Their count sets the steps | even steps |

```sh
multimodal run qwen-image-2.1 'A red kite over a grassy field' --size 512x384 --steps 20 --seed -1 --set guidance_scale=4 --set negative_prompt=blurry -o settings.png
```

```sh
curl -fsS http://127.0.0.1:8000/v1/images/generations \
  -H 'Content-Type: application/json' \
  -d '{"model":"qwen-image-2.1","prompt":"A red kite over a grassy field","size":"512x384","steps":20,"seed":-1,"guidance_scale":4,"negative_prompt":"blurry"}' \
  | jq -er .image_b64 | base64 -d > settings.png
```

A schedule of your own takes the place of `steps`.

```sh
multimodal run qwen-image-2.1 'A red kite over a grassy field' --set 'sigmas=[1,0.9,0.75,0.5,0.25]' -o sigmas.png
```

```sh
curl -fsS http://127.0.0.1:8000/v1/images/generations \
  -H 'Content-Type: application/json' \
  -d '{"model":"qwen-image-2.1","prompt":"A red kite over a grassy field","sigmas":[1,0.9,0.75,0.5,0.25]}' \
  | jq -er .image_b64 | base64 -d > sigmas.png
```

## Precision and memory

BF16 is the default and uses about 34 GB of disk. The ready precisions share a text encoder, VAE and tokenizer. On NVIDIA GPUs, budget about 18 GB of GPU memory for BF16 generation and 23 GB for editing one image at 1024x1024. On AMD GPUs, a 16 GB card is enough for BF16. When the whole model does not fit, the transformer stays in system memory (about 16 GB of it), and 1024x1024 generation needs about 5 GB of GPU memory and editing one image about 9 GB.

For NVIDIA and AMD GPUs with less memory there are `qwen-image-2.1:q8_0` and `qwen-image-2.1:q4_k`. When everything fits, a 1024x1024 image takes about 12 GB of GPU memory with Q8_0 and 8 GB with Q4_K, and editing one image about 16 GB and 13 GB. With less free memory, down to about 8 GB on NVIDIA GPUs and 9 GB on AMD GPUs, they stream a part of the transformer from system memory (about 10 GB of it with Q8_0 and 6 GB with Q4_K). Q8_0 images look like BF16 images; Q4_K changes details. On AMD GPUs, BF16 is faster when it fits.

On Apple silicon, Q8_0 (the default there) and Q4_K run on Metal and the CPU; Metal reads the transformer blocks from the mapped file, so a 16 GB Mac is enough. Q8_0 downloads about 25 GB and Q4_K about 20 GB. See `multimodal show qwen-image-2.1` for available precisions. For conversion and runtime builds, see [Build from source](../build.md#development-builds).

## Turbo

[Qwen Image 2.1 Turbo](https://huggingface.co/Qwen/Qwen-Image-2.1-Turbo) is the publisher's 8-step version of this model, under the same licence. It takes the same requests and settings. By default it runs 8 steps on the checkpoint's own noise schedule with guidance 1. Another `steps` value uses evenly spaced steps instead, and `sigmas` replaces the schedule; neither is shifted. It runs on Linux CPU, CUDA and ROCm, on Windows on the CPU, and on Android phones with 16 GB of memory.

```sh
multimodal pull qwen-image-2.1-turbo
multimodal serve
```

```sh
multimodal run qwen-image-2.1-turbo 'A red kite over a grassy field' --size 1024x1024 --seed 42 -o kite.png
```

```sh
curl -fsS http://127.0.0.1:8000/v1/images/generations \
  -H 'Content-Type: application/json' \
  -d '{"model":"qwen-image-2.1-turbo","prompt":"A red kite over a grassy field","size":"1024x1024","seed":42}' \
  | jq -er .image_b64 | base64 -d > kite.png
```

BF16 is the default, except on phones. Turbo uses the text encoder, VAE and tokenizer of Qwen Image 2.1, so beside an installed Qwen Image 2.1 it adds only its transformer: about 14 GB in BF16 or F16, 28 GB in F32, 8 GB in Q8_0 and 4 GB in Q4_K. The other precisions are `qwen-image-2.1-turbo:f32`, `:f16`, `:q8_0` and `:q4_k`; all five run on the CPU, CUDA and ROCm. `multimodal serve --device cpu` runs them on the processor. On a Windows CPU a 512x512 picture peaked at about 29 GiB of resident memory with BF16, F16 and F32, 23 GiB with `q8_0` and 20 GiB with `q4_k` (the server's peak working set, measured on a 64 GB machine). Turbo is offered on x86-64 Linux (CPU, NVIDIA or AMD) on Windows on the CPU and on Android phones with 16 GB of memory; Arm Linux and macOS are not offered.

On a phone the CPU runs `q8_0`, the default there, `q4_k`, `bf16`, `f16` and `f32`. BF16 is not the default there: on a
16 GB Pixel 9 Pro XL a 512x512 picture takes about 34 minutes with `bf16` or `f16` and peaks at 12.6 GiB and 12.4 GiB, more
memory than a 12 GB phone has. A 512x512 picture takes about 10 minutes and 11 GiB with `q8_0` on a Pixel 10 Pro XL, and about 30 minutes and 12.6 GiB with
`f32` on a Pixel 9 Pro XL, after a download of about 47 GB. At 1024x1024, `q8_0` gave no picture: the phone ran out of
memory after 48 minutes, so pass `--size 512x512` on a phone.

To edit on a phone, set both sizes to 512, because the default `output_resolution`, 1024, runs out of memory. Such an edit
takes about 14 minutes and 12 GiB, and about 16 minutes with two reference pictures.

```sh
multimodal run qwen-image-2.1-turbo 'Make the kite blue and keep the sky as it is' --size 512x512 \
  --set output_resolution=512 --in image=kite.png -o blue-kite.png
```

On NVIDIA GPUs, editing one image at 1024x1024 takes about 20 GB of GPU memory in BF16 or F16, 14 GB in Q8_0, 11 GB in Q4_K and 8 GB in F32; text to image takes less. F32 keeps the transformer in system memory (about 15 GB of it) and streams it to the GPU.

On AMD GPUs, editing one image at 1024x1024 takes about 20 GB of GPU memory in BF16 or F16, 14 GB in Q8_0 and F32 and 11 GB in Q4_K. Text to image takes about 16 GB in BF16 or F16 and 13 GB in F32. With Q8_0 and Q4_K it takes about 21 GB on a 24 GB card, because the server also keeps part of the text encoder on the card while about 7.5 GB stays free, which saves about a second per image. A card with less free memory keeps less of it, down to none: 11 GB in Q8_0 and 8 GB in Q4_K. It also keeps none with `--offload <size>`, or while `multimodal serve` has another model on the card.
