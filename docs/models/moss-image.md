# MOSS-Image image generation

MOSS-Image SFT does text to image.

It is [OpenMOSS-Team/MOSS-Image-SFT](https://huggingface.co/OpenMOSS-Team/MOSS-Image-SFT) (Apache-2.0).

[Benchmarks](../benchmarks/moss-image-sft.md)

## Models

| Model | Precisions |
| --- | --- |
| `moss-image` | `bf16`, `f16`, `f32`, `q8_0`, `q4_k` |

| Feature | Verified or checked on |
| --- | --- |
| Text to image | NVIDIA GPUs with 48 GB, an NVIDIA GPU with 24 GB on Windows (`q4_k` and `q8_0`), an AMD GPU with 24 GB, x86-64 and ARM64 CPUs on Linux, x86-64 CPUs on Windows, an Apple M6 Mac with 16 GB (`q4_k` and `q8_0`, with Metal or on its CPU), a Pixel 10 Pro Android phone with 16 GB (`q4_k` and `q8_0`), an iPhone 16 Plus with Metal (`q4_k`), and an iPhone 17 Pro Max with Metal (`q8_0`) |

## Run it

```sh
multimodal pull moss-image
multimodal serve
```

CLI:

```sh
multimodal run moss-image 'A red fox in fresh snow beside a wooden sign that says "MOSS"' --size 1024x1024 --seed 42 -o fox.png
```

On iPhone, use `--device iphone --size 256x256 --steps 10` for the tested setup. The default is `q4_k`. Select `moss-image:q8_0` to use `q8_0`. The runner can read weights in parts if memory is short.

HTTP:

```sh
curl -fsS http://127.0.0.1:8000/v1/images/generations \
  -H 'Content-Type: application/json' \
  -d '{"model":"moss-image","prompt":"A red fox in fresh snow at sunrise","size":"1024x1024","seed":42}' \
  | jq -er .image_b64 | base64 -d > fox.png
```

## Settings

| Setting | Default | Meaning |
|---|---|---|
| `size`, `width`, `height` | 1024 | 64 to 2048, multiples of 16 |
| `steps` | 50 | 1 to 250 denoising steps; the schedule drops repeated noise levels |
| `seed` | 42 | same seed, same picture (not the same noise as PyTorch); -1 draws one |
| `guidance_scale` | 3 | classifier-free guidance; 1 turns it off |
| `negative_prompt` | empty | used with guidance |
| `max_sequence_length` | 4096 | prompt tokens kept |
| `uncond_skip_layers` | `[22]` | transformer blocks the negative branch leaves out, as the publisher does |
| `slg_layers`, `slg_scale`, `slg_start`, `slg_stop` | off | skip-layer guidance |
| `n` (`-n`) | 1 | up to ten pictures of one prompt, each with the next seed |

## Memory

Peak GPU memory at 1024x1024:

| `bf16` | `f16` | `f32` | `q8_0` | `q4_k` |
| --- | --- | --- | --- | --- |
| 25.7 GiB | 25.2 GiB | 35.1 GiB | 15.3 GiB | 9.3 GiB |

On Windows an NVIDIA card uses `q4_k` by default; `q8_0` also runs there.

The text encoder stays beside the transformer when the card has room. With less free memory, or with `--offload auto`, its layers are read from the file one at a time for each prompt, and the transformer stays on the card. With `bf16` that takes 12.7 GiB at 1024x1024.

## CPU

Peak CPU memory for a 1024x1024 picture at `bf16` and a 512x512 picture at the other precisions:

| `bf16` | `f16` | `f32` | `q8_0` | `q4_k` |
| --- | --- | --- | --- | --- |
| 25 GiB | 23 GiB | 33 GiB | 13 GiB | 7 GiB |

On an AMD card with 24 GB every precision runs; `bf16`, `f16` and `f32` warn that they need more, and read part of the model from the file.
On a 16 GB Mac use `q4_k`; `q8_0` also runs, with a memory warning.
On a 16 GB Android phone use `q4_k`, which is the default there. A 512x512 picture at 10 steps takes about 20 minutes with `q4_k` and 37 with `q8_0`. `q4_k` uses 7 GiB of memory and up to 4 GiB of swap; `q8_0` leaves no memory free.
