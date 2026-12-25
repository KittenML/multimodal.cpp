# Z-Image Turbo

Text to image with [Tongyi-MAI/Z-Image-Turbo](https://huggingface.co/Tongyi-MAI/Z-Image-Turbo) (Apache-2.0). Verified on NVIDIA GPUs with 24 GB, AMD GPUs with 16 and 24 GB
and on x86-64 CPUs. The release packages include it for x86-64 Linux.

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

### Memory

Peak memory of the card at 1024x1024 with the default settings:

| | `bf16`, `f16` | `q8_0` | `q4_k` |
| --- | --- | --- | --- |
| NVIDIA | 20.0 GiB | 14.6 GiB | 11.7 GiB |
| NVIDIA, `--offload auto` on a card with less free memory | 12.7 GiB | 7.6 GiB | 4.9 GiB |
| AMD | 11.9 GiB | 7.3 GiB | 5.0 GiB |
| AMD, `--offload none` | 20.1 GiB | 14.8 GiB | 12.0 GiB |

On NVIDIA the whole model stays on the card by default. `--offload auto` (with `multimodal serve` or `run`) turns offload on when
the model does not fit in the card's free memory; a size such as `--offload 16GB` turns it on when the model does not fit in that
size. The text encoder then stays in system memory and passes through the card one layer at a time, and the last layers of the
transformer are copied in for each picture. The pictures are the same. It costs time: on an RTX 4090 a 1024x1024 picture takes
about 3.5 s instead of 3.1 s (512x512: 1.1 s instead of 0.8 s).

On AMD the text encoder always passes through the card like this, and six of the transformer's 30 layers take turns in the memory
of one while the others compute. The pictures are the same as with the whole model on the card. About 10 GB of the model then
stay in system memory. `--offload none` keeps the whole model on the card instead and saves about 0.3 s per picture: on an
RX 7900 XTX a 1024x1024 picture takes 7.5 s instead of 7.8 s (512x512: 1.9 s instead of 2.2 s).

A size decides only whether to offload. What moves is fixed, so it is not a hard limit: when what stays on the card is more
than the size, the server says so in its log. On a CPU the option does nothing.

## Limits

- The server draws one picture at a time; further requests wait their turn for up to 60 seconds.
- No reference pictures: image-to-image and inpainting are not ported.
- LoRA, ControlNet and batches of prompts are not supported.
- 2048x2048 does not fit a 24 GB card: the request fails with "graph does not fit on the device" (the publisher's
  pipeline with everything on the card runs out of memory there too).
- On 8 cores of an AMD EPYC 9V74 a 256x256 picture takes about 22 seconds and 20 GB of RAM (`bf16`), 18 seconds with `q4_k`.
- `f32` needs more than 24 GB of GPU memory; it runs on a CPU. It has not run on an AMD GPU, so ROCm does not offer it.
- macOS, Arm Linux and Windows packages do not include it yet.
