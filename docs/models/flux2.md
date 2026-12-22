# FLUX.2 Klein 4B

[FLUX.2 [klein] 4B](https://huggingface.co/black-forest-labs/FLUX.2-klein-4B) by Black Forest Labs (Apache-2.0): a distilled 4-step image model for text to image and editing with several reference images.

## Run it

Pull the model, then start [`multimodal serve`](../server.md) in another terminal for the HTTP examples.

```sh
multimodal pull flux2
multimodal serve
```

The HTTP examples use `jq` to extract PNGs.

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

### Image editing

Give up to ten PNG references in order. They may be any size from 64 pixels a side with an aspect ratio up to 8: images above 1 megapixel are scaled down to it and each side is cropped to a multiple of 16, as the publisher does. Without a size, the result takes the size of the first reference.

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

## Settings

Set any of these with `--set name=value`, or under the same name in the HTTP request. `size`, `steps` and `seed` also have flags of their own.

| Setting | Values | Default |
| --- | --- | --- |
| `size`, or `width` and `height` | 64 to 2048, multiples of 16 | the first reference's size, else 1024x1024 |
| `steps` | 1 to 100 | 4 |
| `seed` | 0 or more; -1 picks one and reports it | 417 |
| `sigmas` | 1 to 100 noise levels in (0, 1], replacing the even schedule; sets the step count | none |
| `max_sequence_length` | prompt tokens, 1 to 4096 | 512 |
| `guidance_scale` | 1, the value this distilled model was made for | 1 |

Server config `options`: `device`, `threads`, `stream_text` (keep the text encoder in host memory and stream it layer by layer, saving about 5.5 GB of device memory), `pin_text_weights`, `text_device`, `text_float32`, `direct_vae_decode`, `direct_vae_encode` and `text_layers` (three layers whose outputs condition the image, `[9,18,27]`).

The same seed gives a different picture than diffusers or stable-diffusion.cpp: the initial noise comes from another generator.

## Precision

`f32`, `bf16`, `f16`, `q8_0` and `q4_k` change the image transformer; the text encoder and VAE stay BF16. CUDA defaults to BF16, the publisher's precision.

## Conversion

The pack is built from the publisher's files with [`tools/convert_flux2_klein_gguf.py`](../../tools/convert_flux2_klein_gguf.py).
