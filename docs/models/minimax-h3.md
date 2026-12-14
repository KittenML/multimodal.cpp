# MiniMax-H3-Image

Support is partial. The editing examples use CUDA. Single-image edits and ordered references are unverified on CPU and ROCm. The runner accepts up to two references and has no built-in prompt enhancement.

## Run it

Build the image runner using the [source setup](../build.md#minimax-h3-image) and follow the instructions from `pull` to place the converted pack.

```sh
multimodal pull minimax-h3-image
```

Set `MULTIMODAL_RUNNER_DIR` to the directory containing the built server and start [`multimodal serve`](../server.md) for the HTTP examples. The examples use `jq` to extract PNGs.

### Text to image

Generate a PNG from a text prompt.

```sh
multimodal run minimax-h3-image 'An orange bicycle parked against a teal wall' --size 128x128 --set min_generation_area=16384 --seed 417 -o bicycle.png
```

```sh
curl -fsS http://127.0.0.1:8000/v1/images/generations \
  -H 'Content-Type: application/json' \
  -d '{"model":"minimax-h3-image","prompt":"An orange bicycle parked against a teal wall","width":128,"height":128,"min_generation_area":16384,"seed":417}' \
  | jq -er .image_b64 | base64 -d > bicycle.png
```

### Image editing

On CUDA, use a PNG and describe the edit.

```sh
multimodal run minimax-h3-image 'Paint the bicycle yellow' --size 128x128 --set min_generation_area=16384 --seed 417 --in image=bicycle.png -o edited.png
```

```bash
jq -n --rawfile ref1 <(base64 < bicycle.png | tr -d '\n') \
  '{"model":"minimax-h3-image","prompt":"Paint the bicycle yellow","width":128,"height":128,"min_generation_area":16384,"seed":417,"image":$ref1}' \
  | curl -fsS http://127.0.0.1:8000/v1/images/edits \
  -H 'Content-Type: application/json' --data-binary @- \
  | jq -er .image_b64 | base64 -d > edited.png
```

### Ordered references

On CUDA, pass two PNGs in the order your prompt refers to them. Save the second image as `reference.png`.

```sh
multimodal run minimax-h3-image 'Apply the color palette in the second image to the first' --size 128x128 --set min_generation_area=16384 --seed 417 --in image=bicycle.png --in image=reference.png -o palette.png
```

```bash
jq -n --rawfile ref1 <(base64 < bicycle.png | tr -d '\n') --rawfile ref2 <(base64 < reference.png | tr -d '\n') \
  '{"model":"minimax-h3-image","prompt":"Apply the color palette in the second image to the first","width":128,"height":128,"min_generation_area":16384,"seed":417,"image":[$ref1,$ref2]}' \
  | curl -fsS http://127.0.0.1:8000/v1/images/edits \
  -H 'Content-Type: application/json' --data-binary @- \
  | jq -er .image_b64 | base64 -d > palette.png
```

## Precision and memory

Conversion preserves the publisher's BF16 and F32 tensors by default. Allow about 380 GiB of disk for the checkpoint, cache and converted weights. On CPU, 1024×1024 generation used around 110 GiB of host RAM. CUDA used about 22 GiB of device memory and 109 GiB of host RAM at that size.
