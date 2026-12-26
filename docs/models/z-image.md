# Z-Image Turbo

Text to image, image to image and inpainting with [Tongyi-MAI/Z-Image-Turbo](https://huggingface.co/Tongyi-MAI/Z-Image-Turbo) (Apache-2.0). Text to image is verified
on NVIDIA and AMD GPUs with 24 GB, on x86-64 CPUs and on an Apple M6 Mac with 16 GB, image to image and inpainting on
NVIDIA GPUs and x86-64 CPUs. The release packages include it for x86-64 Linux and macOS, for Windows on the CPU, and
its `q4_k` for Android.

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

## Image to image and inpainting

Give a picture and the model redraws it from part of the way through its schedule, as the publisher's
`ZImageImg2ImgPipeline` does. `strength` (0 to 1, default 0.6) says how much of the schedule runs: more strength, more
change.

```sh
multimodal run z-image 'A red fox in fresh snow at night, stars' --in image=fox.png --size auto -o night.png
```

With a mask, only the marked part is repainted, as `ZImageInpaintPipeline` does (`strength` then defaults to 1). The mask
has the size of the picture. Its transparent pixels are repainted, as in the OpenAI API; a mask without transparency
repaints its white pixels, as diffusers does. The rest of the picture has been through the model's encoder and decoder,
so its pixels differ slightly from the ones you sent, as they do with diffusers.

```sh
multimodal run z-image 'A red fox in fresh snow wearing a green scarf' --in image=fox.png --in mask=mask.png --size auto -o scarf.png
```

Over HTTP, send `image` (and `mask`) to `/v1/images/edits`, base64 in JSON or as files in a form, as the OpenAI SDK does:

```sh
curl -fsS http://127.0.0.1:8000/v1/images/edits \
  -F model=z-image -F prompt='A red fox in fresh snow at night, stars' -F strength=0.6 -F image=@fox.png \
  | jq -er .image_b64 | base64 -d > night.png
```

Over HTTP a request without a size keeps the picture's shape: its sides rounded down to multiples of 16, scaled down to
at most 2048 a side and as many pixels as 2048x1536. 2048x1536 needs about 23 GiB of device memory, so give a size on a smaller card or a CPU.
`multimodal run` makes 1024x1024 unless `--size auto` is given. A picture of another shape than the size asked for is
cropped around its centre.

## Settings

| Setting | Default | Meaning |
|---|---|---|
| `size`, `width`, `height` | 1024 | 64 to 2048, multiples of 16 |
| `steps` | 9 | denoising steps |
| `seed` | 42 | same seed, same picture (not the same noise as PyTorch); -1 draws one |
| `strength` | 0.6, or 1 with a mask | with a picture: how much of the schedule runs on it |
| `n` (`-n`) | 1 | up to ten pictures of one prompt, each with the next seed |
| `guidance_scale` | 0 | Turbo is distilled for 0; above 0 runs classifier-free guidance |
| `negative_prompt` | empty | used with guidance |
| `cfg_normalization`, `cfg_truncation` | 0, 1 | the publisher's guidance controls; `cfg_normalization` also takes true (1) or false (0) over HTTP |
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

On a Mac with 16 GB, Metal runs `q8_0`, the default there, and `q4_k` with the text encoder streamed from the model file
(`--offload` is on by itself there): a 1024x1024 picture takes about 1.5 minutes on an Apple M6. `bf16`, `f16` and `f32`
also stream the transformer's main layers from the file: a picture takes about 2 to 3.5 minutes with `bf16` or `f16`, and
about 4 minutes with `f32`, a 33 GB download.

On the CPU (`--device cpu`) `q8_0` is also the default, about 3.5 minutes for a 512x512 picture. `bf16` and `f16` run
there too, about 6 minutes for a 512x512 picture, but need about 19 GiB: a 16 GB Mac swaps, and says so when a run
starts. `f32` is not offered on a Mac's CPU: a run there was stopped after 15 seconds, because its download had left only
3.2 GiB of disk free and swap was filling it.

A size decides only whether to offload. What moves is fixed, so it is not a hard limit: when what stays on the card is more
than the size, the server says so in its log. On a Mac the size also decides whether the transformer's main layers stream.
On a CPU the option does nothing.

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
- LoRA, ControlNet and batches of prompts are not supported.
- 2048x2048 does not fit a 24 GB card: the request fails with "graph does not fit on the device" (the publisher's
  pipeline with everything on the card runs out of memory there too).
- On a 24 GB AMD card, `bf16` and `f16` at 1024x1024 need the card nearly free (about 22 GiB at the peak); `q8_0` (17 GiB)
  and `q4_k` (14 GiB) leave room for other programs.
- On 8 cores of an AMD EPYC 9V74 a 256x256 picture takes about 22 seconds and 20 GB of RAM (`bf16`), 18 seconds with `q4_k`.
- On a Windows CPU a 512x512 picture peaks at about 25 GiB of resident memory with `bf16` and `f16`, 24 GiB with `q8_0` and
  20 GiB with `q4_k` (the server's peak working set, measured on a 32 GB machine).
- `f32` needs more than 24 GB of memory on an NVIDIA GPU; it runs on a CPU, and on a Mac's GPU by streaming. It has not run
  on an AMD GPU, so ROCm does not offer it.
- Arm Linux packages do not include it yet. Windows packages run it on the CPU only.
