# FLUX.2 Klein 4B image generation

[FLUX.2 [klein] 4B](https://huggingface.co/black-forest-labs/FLUX.2-klein-4B) by Black Forest Labs (Apache-2.0): a distilled 4-step image model for text to image, editing with several reference images and inpainting.

It is offered on x86-64 Linux (NVIDIA, AMD or CPU), on ARM64 Linux (CPU), on Macs with Apple silicon (Metal or CPU), on Windows (CPU or NVIDIA), and
on Android phones with 16 GB of memory at the default `q8_0` (`q4_k` made a 512x512 picture on a 12 GB Galaxy S25).
Inpainting is verified in BF16 on x86-64 Linux on the CPU and on NVIDIA GPUs.

## Run it

Pull the model, then start [`multimodal serve`](../server.md) in another terminal for the HTTP examples.

```sh
multimodal pull flux2
multimodal serve
```

The HTTP examples use `jq` to extract PNGs.

On an x86-64 Linux CPU (`multimodal serve --device cpu`) BF16 takes about 13 GiB of memory (`f32` about 20 GiB, the quantized precisions 7 to 10 GiB; measured at 512x512). On an ARM64 Linux CPU the default is `q8_0`, so that text to image fits a 16 GB machine: a 1024x1024 picture takes about 12 GiB (`bf16` 15 GiB) and about 18 minutes on 8 Neoverse V3 cores. On a Windows CPU a 512x512 picture peaked at about 25 GiB with BF16 or `f16`, 39 GiB with `f32`, about 20 GiB with `fp8` or `nvfp4`, and 12 to 18 GiB with the other quantized precisions (the server's peak working set, which counts the model files' mapped pages).

On an Android phone the CPU runs `q8_0`, the default there, the smaller quantized precisions down to `q2_k`, and `f16`. A
512x512 picture on a Google Pixel 10 Pro XL, a phone with 16 GB of memory:

| Precision | Time | Peak memory |
| --- | --- | --- |
| `q8_0` (default on Android) | 370 s | 10.0 GiB |
| `f16` | 616 s | 12.0 GiB |

`f16` ran out of memory in one of two runs on a 16 GB phone. `bf16` gave no picture on one: a run was stopped
after 30 minutes, and another ran the phone out of memory. `f32`, `fp8` and `nvfp4` are not offered on phones.

Editing runs there too: a 512x512 edit with `q8_0` takes about 10 minutes with `multimodal run`, about 12 through `serve` and
about 11 with two reference pictures, and peaks at 10 GiB. A picture at the default 1024x1024 takes 25 minutes and 11.3 GiB with `q8_0`, and `f16` runs out of
memory at that size, so pass `--size 512x512` on a phone, for edits too: an edit without it takes the size of the first reference.

On a GPU the default keeps the whole model in device memory: up to 15.5 GiB at 1024x1024 on NVIDIA and 16.4 GiB on AMD. With `--offload auto` (or the server options `stream_text` and `pin_text_weights`) the text encoder stays in system memory and the peak is about 9.3 GiB on NVIDIA, for about 0.4 s more per image on an L4, and about 11.3 GiB on a Radeon RX 7900 XTX, for about 0.1 s more.

An NVIDIA GPU, or a Radeon RX 7900 XTX, with less free memory than the model needs runs it too (the Radeon also when a
request would leave less than 1 GiB free), and prints one note: the text encoder stays in system memory, and denoiser blocks that do not fit wait there and are copied in while they run. On an RTX 3070 (8 GB) with a running server, a 512x512 picture takes 1.7 s and a 1024x1024 one 5 s, and the peak system memory is about 9 GiB (12 GiB with `--offload 6GB`). A size such as `--offload 6GB` caps the GPU memory (a size smaller than a request can do with is exceeded, with a note): on an RTX 3090, `--offload 8GB` takes 1.4 s at 512x512 and 3.3 s at 1024x1024, against 0.85 s and 2.8 s with everything on the GPU. `--offload none` keeps every weight on the GPU. Streaming the denoiser does not change the pictures; streaming the text encoder, as `--offload auto` does, changes fine detail.

On an Apple M6 Mac with 16 GB, a 1024x1024 picture on Metal takes about 25 to 40 seconds with `multimodal run` and about
20 with a running server, in `bf16`, the default, in `f16`, `fp8`, `nvfp4` and in the GGUF quantized precisions (`q8_0` to
`q2_k`). On the CPU (`--device cpu`) a 512x512 picture takes about 2 minutes in `bf16`, the default there, and 1.5 to
3.5 minutes in the other precisions. `fp8` and `nvfp4` save no memory on a Mac.

`f32` is not offered on a Mac. On Metal it ran out of memory (`kIOGPUCommandBufferCallbackErrorOutOfMemory`); on the CPU
a run was stopped after 55 seconds, at a 19.9 GiB footprint, when swap had left under 4 GiB of disk.

### Text to image

```sh
multimodal run flux2 'A wooden sign that says HELLO in a sunny garden' --size 1024x1024 --seed 42 -o sign.png
```

```sh
curl -fsS http://127.0.0.1:8000/v1/images/generations \
  -H 'Content-Type: application/json' \
  -d '{"model":"flux2","prompt":"A wooden sign that says HELLO in a sunny garden","size":"1024x1024","seed":42}' \
  | jq -er .image_b64 | base64 -d > sign.png
```

On the local Images page, select **Show rough preview while generating** for the next batch. For the HTTP example above, add `"stream":true,"preview":true` and read the events instead of piping them to `jq`. Each step includes a small PNG in `preview_b64`. Previews are for text to image only.

### Image editing

Give up to ten PNG or JPEG references in order. They may be any size from 64 pixels a side with an aspect ratio up to 8: images above 1 megapixel are scaled down to it and each side is cropped to a multiple of 16, as the publisher does. Without a size, the result takes the size of the first reference, scaled down to at most 2048 pixels a side.

```sh
multimodal run flux2 'Make it night with a full moon' --in image=sign.png -o night.png
```

```bash
jq -n --rawfile ref1 <(base64 < sign.png | tr -d '\n') \
  '{"model":"flux2","prompt":"Make it night with a full moon","image":[$ref1]}' \
  | curl -fsS http://127.0.0.1:8000/v1/images/edits \
  -H 'Content-Type: application/json' --data-binary @- \
  | jq -er .image_b64 | base64 -d > night.png
```

### Inpainting

With a mask, the first reference is repainted only where the mask marks, as the publisher's `Flux2KleinInpaintPipeline` does; further references are shown to the model. The mask has the size of the first reference. Without a size the result is as the publisher makes it: the picture scaled down to 1 megapixel when larger, and stretched so that each side is a multiple of 16. A size can be asked for; a picture and mask of another shape are cropped around their centre. The mask's transparent pixels are repainted, as in the OpenAI API; a mask without transparency repaints its white pixels, as diffusers does. The mask takes effect in blocks of 16 x 16 pixels, and the rest of the picture has been through the model's encoder and decoder, so its pixels differ slightly from the ones you sent. `strength` (default 0.8) is the share of the schedule that runs: with 4 steps, above 0.75 it starts from noise.

```sh
multimodal run flux2 'A wooden sign that says GOODBYE in a sunny garden' --in image=sign.png --in mask=mask.png --size auto -o goodbye.png
```

```sh
curl -fsS http://127.0.0.1:8000/v1/images/edits \
  -F model=flux2 -F prompt='A wooden sign that says GOODBYE in a sunny garden' -F image=@sign.png -F mask=@mask.png \
  | jq -er .image_b64 | base64 -d > goodbye.png
```

## Settings

Set any of these with `--set name=value`, or under the same name in the HTTP request. `size`, `steps` and `seed` also have flags of their own.

| Setting | Values | Default |
| --- | --- | --- |
| `size`, or `width` and `height` | 64 to 2048, multiples of 16 | the first reference's size, else 1024x1024 |
| `steps` | 1 to 100 | 4 |
| `seed` | 0 or more; -1 picks one and reports it | 417 |
| `sigmas` | 1 to 100 noise levels in (0, 1], replacing the even schedule; sets the step count | none |
| `strength` | 0 to 1; with a mask, the share of the schedule that runs | 0.8 |
| `max_sequence_length` | prompt tokens, 1 to 4096 | 512 |
| `guidance_scale` | 1, the value this distilled model was made for | 1 |

`-n 4` (or `"n": 4` over HTTP) makes up to ten pictures of one prompt, each with the next seed.

Server config `options`: `device`, `threads`, `stream_text` (keep the text encoder in host memory and stream it layer by layer, saving about 6 GB of device memory), `pin_text_weights` (GPU only, with `stream_text`), `text_device`, `text_float32`, `direct_vae_decode`, `direct_vae_encode`, `float16_sums` (CUDA, on by default: with `fused_kernels` off or `f32` weights, denoiser attention adds short sums on F16 tensor cores; `false` uses ggml's stock kernels), `fused_kernels` (CUDA, on by default: the image transformer (except with `f32` weights), text encoder and VAE run fused kernels with 16-bit activations; `false` runs the plain ggml operations) and `text_layers` (three layers whose outputs condition the image, `[9,18,27]`).

The same seed gives a different picture than diffusers or stable-diffusion.cpp: the initial noise comes from another generator. The text to image example above (1024x1024, seed 42) writes "HELLLO", with one L too many; the publisher's pipeline writes the same when it is given the same initial noise, and seeds 1, 2 and 5 spell it right.

## Precision

Every precision changes the image transformer only; the VAE stays BF16, and so does the text encoder unless
`--text-encoder` asks for a smaller one (below). `bf16`, the publisher's precision, is the default, except on an ARM64 CPU (`q8_0`, above). Choose another with the model name, for example `multimodal run flux2:fp8 'A red fox' -o fox.png`, or `"model": "flux2:fp8"` over HTTP.

| Precision | On an NVIDIA L4 |
| --- | --- |
| `bf16`, `f16` | About the publisher's pictures. |
| `f32` | Needs more than a 24 GB card unless the text encoder is streamed, which the catalog does; several times slower. |
| `fp8` | The publisher's FP8 file. The fastest choice, with about 3.5 GiB less device memory. |
| `nvfp4` | The publisher's NVFP4 file. About 6 GiB less device memory, but slower than BF16 without FP4 tensor cores, and pictures change more. |
| `q8_0` | As close to the publisher's pictures as `bf16`, about 4 GiB less device memory, a little slower. |
| `q6_k`, `q5_k`, `q5_1`, `q5_0` | Pictures change somewhat. |
| `q4_k`, `q4_1`, `q4_0`, `q3_k` | Pictures change visibly. |
| `q2_k` | Broken: distorted faces and misspelt text. |

Every precision also runs on AMD gfx1100 cards such as the Radeon RX 7900 XTX and on x86-64 and ARM64 Linux CPUs. There `fp8` and `nvfp4` are unpacked to BF16 in memory, so they save neither memory nor time over `bf16`. On the 7900 XTX a repeated 1024x1024 picture takes 2.7 to 3.5 s (`q6_k`, `q2_k` and `f32` about 5.7 s; `f32` streams the text encoder there and peaks at about 18 GiB); on a CPU a 512x512 picture takes from under a minute to 9 minutes, by precision and processor. Windows CPUs run every precision too. On a 4-core Xeon 8573C the first 512x512 picture, load included, took 1.2 to 1.5 minutes with `bf16`, `fp8`, `nvfp4` and the K-quantized precisions, about 2 to 2.5 minutes with `f32`, `f16` and `q8_0`, and 2.5 to 4 minutes with `q4_0`, `q4_1`, `q5_0` and `q5_1`.
Android phones run `q8_0` down to `q2_k`, and `f16`.

The text encoder is `bf16` whatever the transformer's precision. `--text-encoder q8_0` or `q4_k` loads a smaller one
(`run`, `pull` and `serve`; over HTTP, the `text_encoder` field of a picture request or a download). This is supported but
not the optimal path: it is a lower precision, and pictures differ from those of the `bf16` encoder in layout and
detail. Use it when `bf16` does not fit. With the
`q4_k` transformer and the `q4_k` encoder, peak GPU memory at 1024x1024 on an RTX 3090 is 5.9 GiB instead of 9.5 and
peak memory at 256x256 on an x86-64 CPU 4.2 GiB instead of 7.9. An 8 GB RTX 3070 then holds the whole model, so a first
1024x1024 picture takes 8 s instead of 13. The download is 5.5 GB instead of 10.7; the two smaller encoders are Z-Image
Turbo's files (the same Qwen3-4B), stored once for both models.

## Benchmarks

The [benchmark page](../benchmarks/flux-2-klein.md) times `multimodal serve` from the release package with 4 steps. To repeat it:

- NVIDIA: start every engine with `NVIDIA_TF32_OVERRIDE=0`, so no engine computes FP32 matmuls in TF32.
- x86-64 CPU: `taskset -c 0-7 multimodal serve --device cpu` (8 physical cores; the server uses that many threads).

## Conversion

The pack is built from the publisher's files with [`tools/convert_flux2_klein_gguf.py`](../../tools/convert_flux2_klein_gguf.py).
