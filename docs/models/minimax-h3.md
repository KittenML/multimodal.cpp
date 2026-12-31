# MiniMax-H3-Image

MiniMax's licence does not allow using this model or its pictures in the European Union, the United Kingdom, South Korea or the United States. Read the [licence](../licences.md) before you download it.

## Run it

`pull` prints how to convert the publisher's weights. See [model builds](../build.md#model-builds). Allow about 380 GiB of disk.

```sh
multimodal pull minimax-h3-image
```

Then start [`multimodal serve`](../server.md) in another terminal for the HTTP examples. They use `jq` to extract PNGs.

### Text to image

Generate a PNG from a text prompt. The model needs a large canvas: 256x256 or less gives noise.

```sh
multimodal run minimax-h3-image 'An orange bicycle parked against a teal wall' --size 512x384 --set min_generation_area=196608 --seed 417 -o bicycle.png
```

```sh
curl -fsS http://127.0.0.1:8000/v1/images/generations \
  -H 'Content-Type: application/json' \
  -d '{"model":"minimax-h3-image","prompt":"An orange bicycle parked against a teal wall","size":"512x384","min_generation_area":196608,"seed":417}' \
  | jq -er .image_b64 | base64 -d > bicycle.png
```

### Image editing

On CUDA, use a PNG or JPEG and describe the edit.

```sh
multimodal run minimax-h3-image 'Paint the bicycle yellow' --size 512x384 --set min_generation_area=196608 --in image=bicycle.png -o edited.png
```

```sh
curl -fsS http://127.0.0.1:8000/v1/images/edits \
  -F model=minimax-h3-image -F prompt='Paint the bicycle yellow' -F image=@bicycle.png \
  -F size=512x384 -F min_generation_area=196608 \
  | jq -er .image_b64 | base64 -d > edited.png
```

### Ordered references

On CUDA, pass two pictures in the order your prompt refers to them.

```sh
multimodal run minimax-h3-image 'Apply the color palette in the second image to the first' --size 512x384 --set min_generation_area=196608 --in image=bicycle.png --in image=reference.png -o palette.png
```

```sh
curl -fsS http://127.0.0.1:8000/v1/images/edits \
  -F model=minimax-h3-image -F prompt='Apply the color palette in the second image to the first' \
  -F image=@bicycle.png -F image=@reference.png \
  -F size=512x384 -F min_generation_area=196608 \
  | jq -er .image_b64 | base64 -d > palette.png
```

### Generation settings

Set these with `--set name=value`, or under the same name in the HTTP request.

| Setting | Values | Default |
| --- | --- | --- |
| `size`, or `width` and `height` | 32 to 4096. `auto` leaves it to the model | 2048x2048 |
| `min_generation_area` | 1024 to 16777216 pixels. A smaller size is generated at this area | 4194304 |
| `seed` | 0 or more; -1 picks one | 42 |
| `steps` | 6, the schedule of this model | 6 |
| `guidance_scale` | 1, the value this model was made for | 1 |
| `pack_weights` | `on` makes `bf16` smaller on an NVIDIA GPU, `off` leaves it. The picture is the same | `auto`: `on` for RTX 30 and 40 cards with up to 24 GB |

## Precision and memory

`bf16` is the default. `q8_0`, `f16` and `f32` are there too. `q4_k` pictures differ clearly from full precision. On an AMD GPU, use `bf16` in place of `f16`.

| Device | GPU memory | Main memory |
| --- | --- | --- |
| NVIDIA, 24 GB card | 19 GiB | 21 GiB, or 7 GiB with `q8_0` |
| NVIDIA, 32 GB card | 29 GiB, or 21 GiB with `q8_0` | 17 GiB, or 5 GiB with `q8_0` |
| AMD, 24 GB card | 21 GiB | 25 GiB free |
| CPU | | 83 GiB at 256x256 |

A card with 5 GiB free (7 GiB on AMD) is enough even for 2048x2048, but slower. `--offload 12GB` sets a budget, and so does `--max-memory` on `multimodal serve` with an NVIDIA or AMD GPU.

New prompts start fastest with another 46 GiB of main memory free. On AMD with less than 25 GiB free, weights are read from disk at each step, which is several times slower; `f32` needs more still. `q4_k` peaks at about 13 GiB of GPU memory.

With `q8_0` on a 32 GB card, `--offload none` makes new prompts faster.
