# Qwen Image 2.1 image generation

## Run it

The weights are for non-commercial research and evaluation. For the faster 8-step version, see [Turbo](#turbo).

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

Add `"stream":true,"preview":true` for a rough preview after each step.

### Image editing

Give a picture and describe the change. Repeat `--in image=` for up to ten pictures, in order.
The same request gives the same picture, but a picture that differs by one pixel gives a different result.

```sh
multimodal run qwen-image-2.1 'Make the kite blue and keep the sky as it is' --size 256x256 --set output_resolution=256 --in image=kite.png -o blue-kite.png
```

```sh
curl -fsS http://127.0.0.1:8000/v1/images/edits \
  -F model=qwen-image-2.1 -F image=@kite.png -F size=256x256 -F output_resolution=256 \
  -F 'prompt=Make the kite blue and keep the sky as it is' \
  | jq -er .image_b64 | base64 -d > blue-kite.png
```

### Transparency

For a transparent background, write the prompt in this form.  A shorter prompt, such as "a red kite on a transparent background", gives an opaque, pale background.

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

Set these with `--set name=value`, or under the same name in the HTTP request.

```sh
multimodal run qwen-image-2.1 'A red kite over a grassy field' --size 512x384 --steps 20 --seed -1 --set guidance_scale=4 --set negative_prompt=blurry -o settings.png
```

| Setting | Values | Default |
| --- | --- | --- |
| `size`, or `width` and `height` | Multiples of 32. `auto` gives an edit the shape of its last picture | 512x512; for an edit over HTTP `auto` |
| `output_resolution` | Size to which the pictures of an edit are scaled, from 256. Without a size, also the size of the result, and then a multiple of 32 | 1024 |
| `steps` | 1 to 100 | 12 |
| `seed` | 0 or more; -1 picks one | 417 |
| `negative_prompt` | What to avoid. Needs a `guidance_scale` above 1 | none |
| `guidance_scale` | Above 0, up to 100. Works together with a negative prompt | 1 |
| `sigmas` | Your own noise schedule in place of `steps`, such as `[1,0.9,0.75,0.5,0.25]` | even steps |

### Largest requests

| | NVIDIA GPU under Linux x86-64 | Everywhere else |
| --- | --- | --- |
| `width`, `height` | 2752 | 1024 |
| `output_resolution` | 2048 | 1024 |
| Pictures to edit | ten at 1024x1024, on a 48 GB card with `--offload auto` | about three at 1024x1024 |
| Prompt | 4096 tokens | 512 tokens, 4096 for an edit |

- A larger request is refused. A request body is at most 25 MiB, so send many pictures as JPEG.
- A 2048x2048 picture takes about 21 GB in BF16. On a 24 GB card, edits at 2048, edits of four or more pictures and 2752x2752 do not fit on the card: the server retries, so the first one takes longer. `--offload auto` avoids that, and Windows needs it.

## Precision and memory

BF16 is the default, and Q8_0 on Apple silicon, ARM64 Linux CPUs and phones. F32 and F16 are there too. Metal runs only Q8_0 and Q4_K.

| Precision | Download | GPU memory for a 1024x1024 picture | For an edit |
| --- | --- | --- | --- |
| `bf16` | 33 GB | 18 GB | 23 GB |
| `q8_0` | 26 GB | 12 GB | 16 GB |
| `q4_k` | 23 GB | 8 GB | 13 GB |

- With less memory, down to about 9 GB, parts of the model move to main memory (16 GB of it for BF16, 10 for Q8_0, 6 for Q4_K), which is slower. `--offload none` stops this.
- On Windows, add `--offload auto` for this. If your desktop stutters, use `--offload 8GB`.
- On RTX 30, 40 and 50 cards, the same seed can then give a slightly different BF16 picture.
- On AMD, a 16 GB card is enough for BF16.

Without a precision in its name, the model takes Q8_0 on a GPU with less than about 18 GB free, unless BF16 is downloaded.

A 16 GB Mac is enough. See `multimodal show qwen-image-2.1` for the precisions on your computer.

## Turbo

[Qwen Image 2.1 Turbo](https://huggingface.co/Qwen/Qwen-Image-2.1-Turbo) makes a picture in 8 steps, under the same licence. It takes the same requests and settings.

```sh
multimodal run qwen-image-2.1-turbo 'A red kite over a grassy field' --size 1024x1024 --seed 42 -o kite.png
```

```sh
multimodal pull qwen-image-2.1-turbo
curl -fsS http://127.0.0.1:8000/v1/images/generations \
  -H 'Content-Type: application/json' \
  -d '{"model":"qwen-image-2.1-turbo","prompt":"A red kite over a grassy field","size":"1024x1024","seed":42}' \
  | jq -er .image_b64 | base64 -d > kite.png
```

Its default is BF16, and Q8_0 on the CPU of a Mac, an ARM64 Linux computer or a phone. It shares files with Qwen Image 2.1, and beside it adds only this:

| Precision | Download beside 2.1 | GPU memory for a 1024x1024 edit |
| --- | --- | --- |
| `f32` | 28 GB | 8 GB, the rest in main memory |
| `bf16`, `f16` | 14 GB | 20 GB |
| `q8_0` | 8 GB | 14 GB |
| `q4_k` | 4 GB | 11 GB |

- On AMD, Q8_0 and Q4_K can fill 21 GB of a 24 GB card with text encoder weights kept there.
- On Linux, Turbo can keep its 14 GB text encoder locked in main memory after the first picture.
- A Windows CPU needs about 29 GiB at 512x512 in BF16, F16 or F32, 23 in Q8_0, 20 in Q4_K.
- On a CPU or phone, a picture takes minutes, up to about an hour.

On a phone with 16 GB of memory, keep both sizes at 512. A 12 GB phone makes pictures with `q4_k` at 512. On an ARM64 Linux CPU with 16 GB, use 768 for edits. On a 16 GB Mac, a 1024x1024 edit in BF16 or F16 runs out of memory.

```sh
multimodal run qwen-image-2.1-turbo 'Make the kite blue' --size 512x512 --set output_resolution=512 --in image=kite.png -o blue-kite.png
```
