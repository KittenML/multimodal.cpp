# FLUX.2 Klein 4B image generation

[FLUX.2 [klein] 4B](https://huggingface.co/black-forest-labs/FLUX.2-klein-4B) makes, edits and repaints pictures in 4 steps. Its licence is Apache-2.0.

## Run it

Pull the model, then start [`multimodal serve`](../server.md) in another terminal for the HTTP examples.

```sh
multimodal pull flux2
multimodal serve
```

The HTTP examples use `jq` to extract PNGs.

### Text to image

Generate a PNG from a text prompt.

```sh
multimodal run flux2 'A wooden sign that says HELLO in a sunny garden' --size 1024x1024 --seed 1 -o sign.png
```

```sh
curl -fsS http://127.0.0.1:8000/v1/images/generations \
  -H 'Content-Type: application/json' \
  -d '{"model":"flux2","prompt":"A wooden sign that says HELLO in a sunny garden","size":"1024x1024","seed":1}' \
  | jq -er .image_b64 | base64 -d > sign.png
```

Add `"stream":true,"preview":true` for a rough preview after each step, for text to image only.

### Image editing

Give up to ten PNG or JPEG pictures, in order. Without a size, the result takes the size of the first one, up to 2048 a side. Each needs 64 pixels a side or more and an aspect ratio up to 8; large ones are scaled to 1 megapixel and cropped.

```sh
multimodal run flux2 'Make it night with a full moon' --in image=sign.png -o night.png
```

```sh
curl -fsS http://127.0.0.1:8000/v1/images/edits \
  -F model=flux2 -F prompt='Make it night with a full moon' -F image=@sign.png \
  | jq -er .image_b64 | base64 -d > night.png
```

### Inpainting

Repaint a part of a picture. The mask has the size of the picture. Its transparent pixels are repainted, or its white ones if nothing in it is transparent.

```sh
multimodal run flux2 'A wooden sign that says GOODBYE in a sunny garden' --in image=sign.png --in mask=mask.png --size auto -o goodbye.png
```

```sh
curl -fsS http://127.0.0.1:8000/v1/images/edits \
  -F model=flux2 -F prompt='A wooden sign that says GOODBYE in a sunny garden' -F image=@sign.png -F mask=@mask.png \
  | jq -er .image_b64 | base64 -d > goodbye.png
```

- Without a size, a large picture comes back at 1 megapixel, and sides are stretched to multiples of 16. With another size, it is cropped around its centre.
- The mask works in blocks of 16x16 pixels, and pixels outside it still change slightly.

## Settings

Set these with `--set name=value`, or under the same name in the HTTP request.

| Setting | Values | Default |
| --- | --- | --- |
| `size`, or `width` and `height` | 64 to 2048, multiples of 16 | that of the first picture, else 1024x1024 |
| `steps` | 1 to 100 | 4 |
| `seed` | 0 or more; -1 picks one | 417 |
| `n`, or `-n` | 1 to 10 pictures, each with the next seed | 1 |
| `strength` | 0 to 1: how much a masked part may change. At 4 steps, above 0.75 starts from noise | 0.8 |
| `sigmas` | Your own noise schedule in place of `steps`: 1 to 100 numbers above 0 and up to 1 | even steps |
| `max_sequence_length` | Longest prompt in tokens, 1 to 4096 | 512 |
| `guidance_scale` | 1, the value this model was made for | 1 |

## Precision

BF16 is the default, and Q8_0 on phones and ARM64 Linux CPUs.

```sh
multimodal run flux2:q8_0 'A red fox' -o fox.png
```

| Precision | Pictures | GPU memory at 1024x1024 |
| --- | --- | --- |
| `bf16`, `f16` | Like the publisher's | 15.5 GiB on NVIDIA, 16.4 GiB on AMD |
| `fp8` | The publisher's FP8 file, the fastest on NVIDIA | 3.5 GiB less on NVIDIA |
| `nvfp4` | The publisher's NVFP4 file. They change more | 6 GiB less on NVIDIA |
| `q8_0` | Like the publisher's | 4 GiB less |
| `q6_k`, `q5_k`, `q5_1`, `q5_0` | They change somewhat | less |
| `q4_k`, `q4_1`, `q4_0`, `q3_k` | They change visibly | less |
| `q2_k` | Broken: distorted faces and misspelt text | least |
| `f32` | Like the publisher's, but slow. Not on a Mac or phone | about 18 GiB |

- With less GPU memory, an NVIDIA card moves parts of the model to main memory. On AMD, add `--offload 12GB`, which needs 11.3 GiB. On NVIDIA, a size such as `--offload 6GB` sets a limit, and `--offload none` keeps everything on the card. It is slower, and takes about 9 to 12 GiB of main memory.
- A text encoder kept in main memory, as with any offload size, changes fine detail.
- `fp8` and `nvfp4` save no memory on AMD, a CPU or a Mac. `nvfp4` is slower than BF16 on NVIDIA cards without FP4 tensor cores.
- `--text-encoder q4_k` also loads a smaller text encoder. With `flux2:q4_k` the peak is then 5.9 GiB instead of 9.5, and pictures change. The download is 5.5 GB instead of 10.7.
- On an x86-64 Linux CPU at 512x512, BF16 takes about 13 GiB and the quantized precisions 7 to 10 GiB. A Windows CPU needs about 25 GiB for BF16 and 39 for `f32`. A 16 GB Mac is enough.
- An Android phone needs 16 GB, or 12 GB with `q4_k`. Pass `--size 512x512` there, also for edits. `bf16` does not fit a phone, and `f32`, `fp8` and `nvfp4` are not offered there. `f16` runs out of memory at 1024x1024.
- On a phone, a 512x512 picture takes about 6 minutes, and 1024x1024 about 25.
- To convert the publisher's files yourself, use [`tools/convert_flux2_klein_gguf.py`](../../tools/convert_flux2_klein_gguf.py).
