# Qwen Image 2.1 image generation

## Run it

The weights are for non-commercial research and evaluation. When the transformer does not fit on the card, the server keeps as many of its blocks there as the free memory allows and streams the others from system memory, which is slower. On NVIDIA GPUs, BF16 and F16 do this without an option when the card is too small for the transformer, or when a load or a request runs out of memory, and the server then prints a note; `--offload none` never streams. On Windows the driver moves memory instead of failing, so if images are slow there, add `--offload auto`. Because streaming is slower, with less than about 18 GB of free memory `qwen-image-2.1` named without a precision takes Q8_0, unless BF16 is already downloaded; `multimodal run qwen-image-2.1:bf16` keeps BF16. Q8_0 and Q4_K stream without the option. The server looks at the free GPU memory when it places the model, and on Linux ROCm does not count what the desktop, a browser or a game uses. If images get slow or the desktop stutters, for example after you start a game, start the server with `--offload 8GB`. On GeForce RTX 30, 40 and 50 cards, streamed BF16 blocks round slightly differently from blocks on the card, so the same seed can give a slightly different picture when blocks are streamed.

Pull the model, then start [`multimodal serve`](../server.md) in another terminal for the HTTP examples.

```sh
multimodal pull qwen-image-2.1
multimodal serve
```

The HTTP examples use `jq` to extract PNGs.

### Text to image

Generate a PNG from a text prompt.

```sh
multimodal run qwen-image-2.1 'A red kite over a grassy field' --seed 42 -o kite.png
```

```sh
curl -fsS http://127.0.0.1:8000/v1/images/generations \
  -H 'Content-Type: application/json' \
  -d '{"model":"qwen-image-2.1","prompt":"A red kite over a grassy field","seed":42}' \
  | jq -er .image_b64 | base64 -d > kite.png
```

For text to image, both versions support **Show rough preview while generating** on the local Images page. In the HTTP example, add `"stream":true,"preview":true` and read the events instead of piping them to `jq`. Each step that changes the noise level includes a small PNG in `preview_b64`.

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

The generated PNGs have an alpha channel. For a transparent background, write the prompt in the form the publisher recommends: `This is an RGBA image with transparency. <your description>. The image has alpha channel and the background is transparent.` A shorter request, such as "a red kite on a transparent background", gives an opaque, pale background, here and in the publisher's own pipeline. Turbo takes the same prompt.

```sh
multimodal run qwen-image-2.1 'This is an RGBA image with transparency. A red paper kite. The image has alpha channel and the background is transparent.' --size 256x256 --seed 42 -o transparent.png
```

```sh
curl -fsS http://127.0.0.1:8000/v1/images/generations \
  -H 'Content-Type: application/json' \
  -d '{"model":"qwen-image-2.1","prompt":"This is an RGBA image with transparency. A red paper kite. The image has alpha channel and the background is transparent.","size":"256x256","seed":42}' \
  | jq -er .image_b64 | base64 -d > transparent.png
```

### Generation settings

Set any of these with `--set name=value`, or under the same name in the HTTP request. `size`, `steps` and `seed` also have flags of their own.

| Setting | Values | Default |
| --- | --- | --- |
| `size`, or `width` and `height` | 32 to 2752, multiples of 32 (to 1024 unless on an NVIDIA GPU under Linux x86-64, see below). `auto` gives an edit the shape of its last reference | 512x512; an edit over HTTP: `auto` |
| `output_resolution` | 32 to 2048 (to 1024 elsewhere, as above), at least 256 for edits. Scales the references of an edit. Without a size, it also sets the size of the picture and must be a multiple of 32 | 1024 |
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

### Largest requests

| Limit | NVIDIA GPU under Linux x86-64 | Everywhere else: AMD, Apple, CPU, Windows, Linux Arm, Android |
| --- | --- | --- |
| `width`, `height` | 2752 | 1024 |
| `output_resolution` | 2048 | 1024 |
| Prompt | 4096 tokens | 512 tokens for text to image, 4096 for an edit with its references; the template's tokens count |
| References and picture together | ten references at 1024x1024 and a 2048x2048 picture | about three references at 1024x1024 and a 1024x1024 picture |

The larger sizes have run only on NVIDIA GPUs under Linux x86-64. Elsewhere a request that does not fit in memory may get the server killed instead of returning an error, so it is refused with the limit that applies. A request body is at most 25 MiB, so ten references fit only when they average about 1.8 MB each; send larger sets as JPEG.

Larger pictures and more references need more memory. In BF16 on an RTX 4090, a 2048x2048 or 2752x1536 Turbo picture takes about 24 seconds and 21 GB of GPU memory, and making a 2048x2048 picture from one 1024x1024 reference about 23 GB. On a 24 GB card, edits at `output_resolution` 2048, edits with four or more references at 1024 and 2752x2752 pictures do not fit with the whole transformer on the card. The server notices when such a request runs out of memory, keeps a part of the transformer in system memory and runs the request again, so the first one takes longer. `--offload auto` on `multimodal serve` or `multimodal run` saves that first attempt for those edits, and Windows needs it. Ten references at 1024 need a 48 GB card with `--offload auto`.

## Precision and memory

BF16 is the default and uses about 34 GB of disk. The ready precisions share a text encoder, VAE and tokenizer. On NVIDIA GPUs, budget about 18 GB of GPU memory for BF16 generation and 23 GB for editing one image at 1024x1024. On AMD GPUs, a 16 GB card is enough for BF16. When the whole model does not fit, the transformer stays in system memory (about 16 GB of it), and 1024x1024 generation needs about 5 GB of GPU memory and editing one image about 9 GB.

For NVIDIA and AMD GPUs with less memory there are `qwen-image-2.1:q8_0` and `qwen-image-2.1:q4_k`. When everything fits, a 1024x1024 image takes about 12 GB of GPU memory with Q8_0 and 8 GB with Q4_K, and editing one image about 16 GB and 13 GB. With less free memory, down to about 8 GB on NVIDIA GPUs and 9 GB on AMD GPUs, they stream a part of the transformer from system memory (about 10 GB of it with Q8_0 and 6 GB with Q4_K). Q8_0 images look like BF16 images; Q4_K changes details. On AMD GPUs, BF16 is faster when it fits.

On Apple silicon, Q8_0 (the default there) and Q4_K run on Metal and the CPU; Metal reads the transformer blocks from the mapped file, so a 16 GB Mac is enough, at 1024x1024 too (edits were checked with one reference picture). Q8_0 downloads about 25 GB and Q4_K about 20 GB. See `multimodal show qwen-image-2.1` for available precisions. For conversion and runtime builds, see [Build from source](../build.md#development-builds).

## Turbo

[Qwen Image 2.1 Turbo](https://huggingface.co/Qwen/Qwen-Image-2.1-Turbo) is the publisher's 8-step version of this model, under the same licence. It takes the same requests and settings. By default it runs 8 steps on the checkpoint's own noise schedule with guidance 1. Another `steps` value uses evenly spaced steps instead, and `sigmas` replaces the schedule; neither is shifted. It runs on x86-64 Linux (CPU, CUDA and ROCm), on ARM64 Linux (CPU), on Macs with Apple silicon (Metal and CPU), on Windows (CPU or NVIDIA), and on Android phones with 16 GB of memory.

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

BF16 is the default on x86-64 Linux, Windows (CPU or NVIDIA) and Mac Metal. Turbo uses the text encoder, VAE and tokenizer of Qwen Image 2.1, so beside an installed Qwen Image 2.1 it adds only its transformer: about 14 GB in BF16 or F16, 28 GB in F32, 8 GB in Q8_0 and 4 GB in Q4_K. The other precisions are `qwen-image-2.1-turbo:f32`, `:f16`, `:q8_0` and `:q4_k`. All five run on x86-64 Linux (CPU, NVIDIA or AMD), ARM64 Linux (CPU) and Windows (CPU or NVIDIA). A Mac runs `bf16`, `f16`, `q8_0` and `q4_k` with Metal and `q8_0` and `q4_k` on its CPU. `multimodal serve --device cpu` runs them on the processor. On a Windows CPU a 512x512 picture peaked at about 29 GiB of resident memory with BF16, F16 and F32, 23 GiB with `q8_0` and 20 GiB with `q4_k` (the server's peak working set, measured on a 64 GB machine).

On an ARM64 Linux CPU the default is `q8_0`, so that text to image fits a 16 GB machine: a 1024x1024 picture takes about 12 GiB of memory and 32 minutes on 8 Neoverse V3 cores.

On a 12 GB Galaxy S25, `q4_k` made a 512x512 picture in 11 to 15 minutes with `qwen-image-2.1-turbo` and about 16 minutes with `qwen-image-2.1`, each in 6.5 GiB.

An edit there needs more. At the default `output_resolution` of 1024, which sizes the reference, a 512x512 or 1024x1024 edit does not fit in 16 GB with `q8_0`, and `q4_k` does not fit the 1024x1024 one either. Set `output_resolution` to 768; a 768x768 edit then takes about 13 GiB and 23 minutes:

```sh
multimodal run qwen-image-2.1-turbo 'Make the kite blue' --size 768x768 --set output_resolution=768 --in image=kite.png -o blue-kite.png
```

On an Apple M6 Mac with 16 GB, Metal takes about 4.5 minutes for a 1024x1024 picture in `bf16`, the default, about 7 in `f16`, under 3 in `q8_0` and 2 in `q4_k`. A 512x512 edit in `bf16` takes about 9 minutes. A 1024x1024 edit in `bf16` or `f16` runs out of Metal memory. On the CPU `q8_0` is the default, about 4 minutes for a 512x512 picture (`q4_k`: 5 minutes). CPU `bf16` does not fit in 16 GB.

On Android the CPU runs `q8_0` by default and also offers `q4_k`, `bf16`, `f16` and `f32`. On a 16 GB Pixel 9 Pro XL, earlier CPU profiling took about 34 minutes per 512x512 picture in `bf16` and `f16`, with peak resident memory of 12.6 GiB and 12.4 GiB, respectively. The stock CLI took about 38 minutes in `bf16`.
A 512x512 picture takes about 10 minutes and 11 GiB with `q8_0` on a Pixel 10 Pro XL, and about 30 minutes and 12.6 GiB with
`f32` on a Pixel 9 Pro XL, after a download of about 47 GB. At 1024x1024, `q8_0` ran out of memory after 48 minutes, so pass
`--size 512x512` on a phone.

For a `q8_0` edit on a phone, set both sizes to 512. The default `output_resolution` of 1024 runs out of memory. Editing takes
about 14 minutes and 12 GiB, or about 16 minutes with two reference pictures. On a 16 GB Pixel 9 Pro XL, a stock HTTP 512×512 edit with one reference took about 48 minutes in BF16 and 43 minutes in F16.

```sh
multimodal run qwen-image-2.1-turbo 'Make the kite blue and keep the sky as it is' --size 512x512 \
  --set output_resolution=512 --in image=kite.png -o blue-kite.png
```

On NVIDIA GPUs, editing one image at 1024x1024 takes about 20 GB of GPU memory in BF16 or F16, 14 GB in Q8_0, 11 GB in Q4_K and 8 GB in F32; text to image takes less. F32 keeps the transformer in system memory (about 15 GB of it) and streams it to the GPU. With less free memory, down to about 8 GB, BF16 and F16 stream a part of the transformer on their own: a 12 GB RTX 5070 took about 8 s for a 512x512 picture, 11 s for a 1024x1024 one and 13 s for a 1024 edit in BF16, with about 8 GB of GPU memory. On Linux, Turbo in BF16, F16, Q8_0 and Q4_K page-locks the 14 GB text encoder in system memory after its first picture, so the GPU reads it faster; pictures are the same either way. A computer or container with less than 42 GB of memory or less than 19 GB of it free, Windows, or a driver that cannot page-lock a file (NVIDIA's open kernel module on Linux 6.8, for one) reads the encoder from its file instead: supported, but not the fastest path (up to about 0.4 s more per picture; a computer that copies memory quickly loses little).

On AMD GPUs, editing one image at 1024x1024 takes about 20 GB of GPU memory in BF16 or F16, 14 GB in Q8_0 and F32 and 11 GB in Q4_K. Text to image takes about 16 GB in BF16 or F16 and 13 GB in F32. With Q8_0 and Q4_K it takes about 21 GB on a 24 GB card, because the server also keeps part of the text encoder on the card while about 7.5 GB stays free, which saves about a second per image. A card with less free memory keeps less of it, down to none: 11 GB in Q8_0 and 8 GB in Q4_K. It also keeps none with `--offload <size>`, or while `multimodal serve` has another model on the card.
