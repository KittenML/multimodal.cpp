# Z-Image Turbo

Text to image with [Tongyi-MAI/Z-Image-Turbo](https://huggingface.co/Tongyi-MAI/Z-Image-Turbo) (Apache-2.0). Verified on NVIDIA and AMD GPUs with 24 GB
and on x86-64 CPUs. The release packages include it for x86-64 Linux, for Windows on the CPU, and its `q4_k` for Android.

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

By default the whole model stays on the card. At 1024x1024 `bf16` and `f16` peak at about 20.0 GiB, `q8_0` at 14.6 GiB and
`q4_k` at 11.7 GiB on NVIDIA (22.0, 16.6 and 13.9 GiB on AMD).

`--offload auto` (with `multimodal serve` or `run`) turns offload on when the model does not fit in the card's free memory; a
size such as `--offload 16GB` turns it on when the model does not fit in that size. The text encoder then stays in system
memory and passes through the card one layer at a time, and the last layers of the transformer are copied in for each picture.
The pictures are the same. At 1024x1024 `bf16` and `f16` then peak at about 12.7 GiB, `q8_0` at 7.6 GiB and `q4_k` at
4.9 GiB on NVIDIA (on AMD: `bf16` and `f16` 12.9 GiB, `q8_0` 8.7 GiB). It costs time: on an RTX 4090 a 1024x1024 picture takes about 3.5 s instead of 3.1 s (512x512: 1.1 s instead
of 0.8 s), on an RX 7900 XTX about 10.9 s instead of 7.8 s (512x512: 5.2 s instead of 2.0 s).

A size decides only whether to offload. What moves is fixed, so it is not a hard limit: when what stays on the card is more
than the size, the server says so in its log. On a CPU the option does nothing.

### On an Android phone

A phone with 16 GB of memory runs `q4_k`, the default there. `q8_0`, `bf16`, `f16` and `f32` ran such a phone out of memory.
On a Pixel 10 Pro XL, a 512x512 picture takes about 9 minutes and 11 GiB. A picture at the default 1024x1024 takes about 41 minutes and
11.4 GiB, so pass `--size 512x512` on a phone.

```sh
multimodal pull z-image
multimodal run z-image 'A red fox in fresh snow at sunrise' --size 512x512 -o fox.png
```

## Limits

- The server draws one picture at a time; further requests wait their turn for up to 60 seconds.
- No reference pictures: image-to-image and inpainting are not ported.
- LoRA, ControlNet and batches of prompts are not supported.
- 2048x2048 does not fit a 24 GB card: the request fails with "graph does not fit on the device" (the publisher's
  pipeline with everything on the card runs out of memory there too).
- On a 24 GB AMD card, `bf16` and `f16` at 1024x1024 need the card nearly free (about 22 GiB at the peak); `q8_0` (17 GiB)
  and `q4_k` (14 GiB) leave room for other programs.
- On 8 cores of an AMD EPYC 9V74 a 256x256 picture takes about 22 seconds and 20 GB of RAM (`bf16`), 18 seconds with `q4_k`.
- On a Windows CPU a 512x512 picture peaks at about 25 GiB of resident memory with `bf16` and `f16`, 24 GiB with `q8_0` and
  20 GiB with `q4_k` (the server's peak working set, measured on a 32 GB machine).
- `f32` needs more than 24 GB of GPU memory; it runs on a CPU. It has not run on an AMD GPU, so ROCm does not offer it.
- macOS and Arm Linux packages do not include it yet. Windows packages run it on the CPU only.
