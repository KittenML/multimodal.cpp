# Z-Image Turbo image generation

[Z-Image Turbo](https://huggingface.co/Tongyi-MAI/Z-Image-Turbo) makes, changes and repaints pictures. Its licence is Apache-2.0.

## Run it

Pull the model, then start [`multimodal serve`](../server.md) in another terminal for the HTTP examples.

```sh
multimodal pull z-image
multimodal serve
```

The HTTP examples use `jq` to extract PNGs.

### Text to image

Generate a PNG from a text prompt.

```sh
multimodal run z-image 'A red fox in fresh snow at sunrise' --size 1024x1024 --seed 42 -o fox.png
```

```sh
curl -fsS http://127.0.0.1:8000/v1/images/generations \
  -H 'Content-Type: application/json' \
  -d '{"model":"z-image","prompt":"A red fox in fresh snow at sunrise","size":"1024x1024","seed":42}' \
  | jq -er .image_b64 | base64 -d > fox.png
```

Add `"stream":true,"preview":true` for a rough preview after each step.

## Image to image and inpainting

Give a picture and describe the new one. A higher `strength` changes more.

```sh
multimodal run z-image 'A red fox in fresh snow at night, stars' --in image=fox.png --size auto --set strength=0.6 -o night.png
```

```sh
curl -fsS http://127.0.0.1:8000/v1/images/edits \
  -F model=z-image -F prompt='A red fox in fresh snow at night, stars' -F strength=0.6 -F image=@fox.png \
  | jq -er .image_b64 | base64 -d > night.png
```

Add a mask of the same size to repaint only a part. Its transparent pixels are repainted, or its white ones if nothing in it is transparent.

```sh
multimodal run z-image 'A red fox in fresh snow wearing a green scarf' --in image=fox.png --in mask=mask.png --size auto -o scarf.png
```

```sh
curl -fsS http://127.0.0.1:8000/v1/images/edits \
  -F model=z-image -F prompt='A red fox in fresh snow wearing a green scarf' -F image=@fox.png -F mask=@mask.png \
  | jq -er .image_b64 | base64 -d > scarf.png
```

- Over HTTP, an edit without a size keeps the picture's shape, up to 2048x1536 pixels. That needs about 23 GiB, so give a size on a smaller card or a CPU.
- A picture of another shape than the size is cropped around its centre.
- Pixels outside a mask still change slightly.

## Settings

Set these with `--set name=value`, or under the same name in the HTTP request.

| Setting | Values | Default |
|---|---|---|
| `size`, or `width` and `height` | 64 to 2048, multiples of 16. `auto` keeps the shape of the picture | 1024x1024; for an edit over HTTP `auto` |
| `steps` | 1 to 100 | 9 |
| `seed` | 0 or more; -1 picks one | 42 |
| `n`, or `-n` | 1 to 10 pictures, each with the next seed | 1 |
| `strength` | 0 to 1, with a picture | 0.6, or 1 with a mask |
| `guidance_scale` | 0 to 20. The model was made for 0 | 0 |
| `negative_prompt` | What to avoid, with guidance | none |
| `cfg_normalization`, `cfg_truncation` | The publisher's guidance controls: 0 to 100, and 0 to 1 | 0, 1 |
| `max_sequence_length` | Longest prompt in tokens, 1 to 4096 | 512 |
| `sigmas` | Your own noise schedule in place of `steps` | none |
| `publisher_precision` | `true` computes as precisely as the publisher's code, which is slower | `false` |

No LoRA or ControlNet. A request that waits for another picture fails after 60 seconds on a GPU, 10 minutes on a CPU.

### Memory

BF16 is the default. A Mac and other ARM computers have smaller defaults: `q8_0` on a Mac, `q4_k` on ARM64 Linux and phones.

| GPU memory at 1024x1024 | `bf16`, `f16` | `q8_0` | `q4_k` |
| --- | --- | --- | --- |
| NVIDIA | 20.0 GiB | 14.6 GiB | 11.7 GiB |
| NVIDIA, `--offload 12GB` | 10.6 GiB | 7.9 GiB | 5.0 GiB |
| Radeon RX 7000 and 9000 | 19.8 GiB | 14.4 GiB | 11.7 GiB |
| The same, `--offload auto` | 11.5 GiB | 7.0 GiB | 4.6 GiB |
| Other AMD GPUs | 22.1 GiB | 16.6 GiB | 13.9 GiB |
| The same, `--offload auto` | 12.9 GiB | 8.7 GiB | |

- With less GPU memory, an NVIDIA card moves parts of the model to main memory (up to about 14 GB). On AMD, add `--offload auto` (up to 10 GiB). It is slower; the pictures are the same.
- `--offload none` keeps everything on the card. A size too small for the request is exceeded, with a note.
- `f32` needs `--offload auto` on a 24 GB card. On Windows, use `--device cpu` for it.
- 2048x2048 does not fit a 24 GB card: it fails with `graph does not fit on the device`.
- Without a precision in its name, the model takes `q8_0` when `bf16` does not fit the GPU and is not downloaded.
- `--text-encoder q4_k` (or `q8_0`; `text_encoder` over HTTP) loads a smaller text encoder, a 6.5 GB download instead of 11.7. With `z-image:q4_k` the peak is then about 7 GiB, so an 8 GB card needs no offload. Pictures change.
- A 16 GB Mac is enough. On an ARM64 Linux CPU, `q4_k` takes about 13 GiB, `q8_0` 16 GiB and `bf16` 21 GiB. A Windows CPU needs 20 to 25 GiB at 512x512.
- A 16 GB Mac swaps with `bf16` or `f16` on its CPU. `f32` runs only on its GPU and is a 33 GB download.
- The first picture after a server start takes longer. A 1024x1024 picture takes minutes on a Mac, and can take most of an hour on a CPU.

### On an Android phone

A phone with 16 GB of memory runs `q4_k`. With 12 GB, add the smaller text encoder. Other precisions run out of memory.

Pass `--size 512x512`: it takes about 10 minutes, and the default 1024x1024 about 40.

```sh
multimodal run z-image 'A red fox in fresh snow at sunrise' --size 512x512 --text-encoder q4_k -o fox.png
```
