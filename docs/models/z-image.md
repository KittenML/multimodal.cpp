# Z-Image Turbo

Text to image with [Tongyi-MAI/Z-Image-Turbo](https://huggingface.co/Tongyi-MAI/Z-Image-Turbo) (Apache-2.0). Verified on NVIDIA and AMD GPUs with 24 GB,
on x86-64 CPUs and, for `q4_k`, on a 16 GB Apple M6 Mac (GPU and CPU).

## Run it

```sh
multimodal pull z-image
multimodal serve
```

On a Mac use `z-image:q4_k`: it is the precision that fits 16 GB, and the one that runs on the Mac GPU.

```sh
multimodal run z-image 'A red fox in fresh snow at sunrise' --size 1024x1024 --seed 42 -o fox.png
```

```sh
curl -fsS http://127.0.0.1:8000/v1/images/generations \
  -H 'Content-Type: application/json' \
  -d '{"model":"z-image","prompt":"A red fox in fresh snow at sunrise","size":"1024x1024","seed":42}' \
  | jq -er .image_b64 | base64 -d > fox.png
```

## Settings

| Setting | Default | Meaning |
|---|---|---|
| `size`, `width`, `height` | 1024 | 64 to 2048, multiples of 16 |
| `steps` | 9 | denoising steps |
| `seed` | 42 | same seed, same picture (not the same noise as PyTorch); -1 draws one |
| `guidance_scale` | 0 | Turbo is distilled for 0; above 0 runs classifier-free guidance |
| `negative_prompt` | empty | used with guidance |
| `cfg_normalization`, `cfg_truncation` | 0, 1 | the publisher's guidance controls |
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

## Limits

- The server draws one picture at a time; further requests wait their turn for up to 60 seconds.
- No reference pictures: image-to-image and inpainting are not ported.
- LoRA, ControlNet and batches of prompts are not supported.
- 2048x2048 does not fit a 24 GB card: the request fails with "graph does not fit on the device" (the publisher's
  pipeline with everything on the card runs out of memory there too). On NVIDIA, 1024x1024 peaks at about 21.2 GB.
- On a 24 GB AMD card, `bf16` and `f16` at 1024x1024 need the card nearly free (about 24 GB at the peak). With 0.7 GB
  held by other programs the request does not finish; `q8_0` (19 GB) and `q4_k` (16 GB) fit.
- On 8 cores of an AMD EPYC 9654 a 256x256 picture takes about 25 seconds and 20 GB of RAM.
- `f32` needs more than 24 GB of GPU memory; it runs on a CPU.
- On a Mac the precisions other than `q4_k` run on the CPU.
- Arm Linux and Windows are not verified.
