# MiniMax-H3-Image

## Run it

MiniMax's licence does not allow using this model or its pictures in the European Union, the United Kingdom, South Korea or the United States. Read the [licence](../licences.md) before you download it.

Follow the instructions from `pull` to convert and install the model pack.

```sh
multimodal pull minimax-h3-image
```

Start [`multimodal serve`](../server.md) for the HTTP examples. The examples use `jq` to extract PNGs.

### Text to image

Generate a PNG from a text prompt. The examples generate at 512x384: the model needs a large canvas, and at 256x256 or below (with `min_generation_area` lowered to allow it) the picture is noise, as with the publisher's own pipeline.

```sh
multimodal run minimax-h3-image 'An orange bicycle parked against a teal wall' --size 512x384 --set min_generation_area=196608 --seed 417 -o bicycle.png
```

```sh
curl -fsS http://127.0.0.1:8000/v1/images/generations \
  -H 'Content-Type: application/json' \
  -d '{"model":"minimax-h3-image","prompt":"An orange bicycle parked against a teal wall","width":512,"height":384,"min_generation_area":196608,"seed":417}' \
  | jq -er .image_b64 | base64 -d > bicycle.png
```

### Image editing

On CUDA, use a PNG or JPEG and describe the edit.

```sh
multimodal run minimax-h3-image 'Paint the bicycle yellow' --size 512x384 --set min_generation_area=196608 --seed 417 --in image=bicycle.png -o edited.png
```

```bash
jq -n --rawfile ref1 <(base64 < bicycle.png | tr -d '\n') \
  '{"model":"minimax-h3-image","prompt":"Paint the bicycle yellow","width":512,"height":384,"min_generation_area":196608,"seed":417,"image":$ref1}' \
  | curl -fsS http://127.0.0.1:8000/v1/images/edits \
  -H 'Content-Type: application/json' --data-binary @- \
  | jq -er .image_b64 | base64 -d > edited.png
```

### Ordered references

On CUDA, pass two PNGs in the order your prompt refers to them. Save the second image as `reference.png`.

```sh
multimodal run minimax-h3-image 'Apply the color palette in the second image to the first' --size 512x384 --set min_generation_area=196608 --seed 417 --in image=bicycle.png --in image=reference.png -o palette.png
```

```bash
jq -n --rawfile ref1 <(base64 < bicycle.png | tr -d '\n') --rawfile ref2 <(base64 < reference.png | tr -d '\n') \
  '{"model":"minimax-h3-image","prompt":"Apply the color palette in the second image to the first","width":512,"height":384,"min_generation_area":196608,"seed":417,"image":[$ref1,$ref2]}' \
  | curl -fsS http://127.0.0.1:8000/v1/images/edits \
  -H 'Content-Type: application/json' --data-binary @- \
  | jq -er .image_b64 | base64 -d > palette.png
```

### Generation settings

Set any of these with `--set name=value`, or under the same name in the HTTP request. `size` and `seed` also have flags of their own.

| Setting | Values | Default |
| --- | --- | --- |
| `size`, or `width` and `height` | 32 to 4096; `auto` leaves the size to the model | 2048x2048 |
| `min_generation_area` | 1024 to 16777216 pixels. A smaller size is generated at this area, up to 4096 per side | 4194304 |
| `seed` | 0 or more; -1 picks one and reports it | 42 |
| `steps` | 6, the schedule of this distilled model | 6 |
| `guidance_scale` | 1, the value this distilled model was made for | 1 |
| `pack_weights` | `on` stores the `bf16` denoising layers in 13 bits a value on an NVIDIA GPU, `off` as they are; the image is the same. `auto` is `on` for cards of the RTX 30 and 40 generations with up to 24 GB. An image with another choice than the last one loads the layers again | `auto` |

```sh
multimodal run minimax-h3-image 'An orange bicycle parked against a teal wall' --size 512x384 --set min_generation_area=196608 --seed -1 -o settings.png
```

```sh
curl -fsS http://127.0.0.1:8000/v1/images/generations \
  -H 'Content-Type: application/json' \
  -d '{"model":"minimax-h3-image","prompt":"An orange bicycle parked against a teal wall","size":"512x384","min_generation_area":196608,"seed":-1}' \
  | jq -er .image_b64 | base64 -d > settings.png
```

## Precision and memory

Conversion preserves the publisher's BF16 and F32 tensors by default. Allow about 380 GiB of disk for the checkpoint, cache and converted weights. On CPU, 256×256 generation used about 83 GiB of host RAM.

On CUDA, denoising layers stay in device memory, about 19 GiB on an RTX 4090 and 29 GiB on an RTX 5090 (`q8_0` 21 GiB). With `--set pack_weights=on` it is 25 GiB on an RTX 5090, and images of 2048×2048 take a little longer. With `--offload none`, `q8_0` takes 29 GiB on a 32 GB card for faster new prompts. With less free memory fewer layers stay on the card and images take longer; 5 GiB are enough for 2048×2048. Set a budget with `--offload SIZE`; a `--max-memory` that you give `multimodal serve` on an NVIDIA or AMD GPU is one too. The runner holds 17 GiB of host RAM with an RTX 5090 and 21 GiB with an RTX 4090 (`q8_0` 5 and 7 GiB), more with a smaller budget. New prompts start fastest when another 46 GiB are free for the text encoder's files. `q4_k` peaks at about 13 GiB, but its images differ clearly from full precision.

On AMD too, the layers that do not fit on the card stream from page-locked host memory: 24 of the 50, about 17 GiB, on an RX 7900 XTX, where 7 GiB of the card are enough for 2048×2048. That takes about 25 GiB of free host RAM. With less, they are read from the converted files at every step: supported, but not the optimal path, 147 s instead of 38 s for a 1024×1024 image on that card. `f32` streams twice the bytes and takes that path with 32 GB of RAM: 247 s. `f16` does not work on AMD GPUs yet; use the default BF16.
