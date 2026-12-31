# MOSS-Image image generation

MOSS-Image SFT does text to image.

It is [OpenMOSS-Team/MOSS-Image-SFT](https://huggingface.co/OpenMOSS-Team/MOSS-Image-SFT) (Apache-2.0).

## Models

| Model | Precisions |
| --- | --- |
| `moss-image` | `bf16`, `f16`, `f32`, `q8_0`, `q4_k` |

| Feature | Verified or checked on |
| --- | --- |
| Text to image | an NVIDIA GPU with 48 GB and, with `bf16`, x86-64 CPUs, both on Linux |

## Run it

```sh
multimodal pull moss-image
multimodal serve
```

CLI:

```sh
multimodal run moss-image 'A red fox in fresh snow beside a wooden sign that says "MOSS"' --size 1024x1024 --seed 42 -o fox.png
```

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
| `steps` | 50 | denoising steps; the schedule drops repeated noise levels |
| `seed` | 42 | same seed, same picture (not the same noise as PyTorch); -1 draws one |
| `guidance_scale` | 3 | classifier-free guidance; 1 turns it off and takes about half the time |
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

The text encoder stays beside the transformer when the card has room. With less free memory, or with `--offload auto`, its layers are read from the file one at a time for each prompt, and the transformer stays on the card. With `bf16` that takes 12.7 GiB at 1024x1024 and about 5 s more per picture.

## CPU

`--device cpu` runs `bf16` in about 23 GiB of memory. It is slow: a 256x256 picture in 20 steps took about 3 minutes on 16 threads.

## Limits

- Text to image only. Image editing with LoRAs, prompt enhancement and layout prompts are not supported.
- No step previews.
