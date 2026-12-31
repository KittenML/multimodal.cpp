# FLUX.3 Image Klein image generation

## Run it

The weights are under the FLUX Kommunity License. See [Licences](../licences.md).

Pull the model, then start [`multimodal serve`](../server.md) in another terminal for the HTTP examples.

```sh
multimodal pull flux
multimodal serve
```

The HTTP examples use `jq` to extract PNGs.

### Text to image

Generate a PNG from a text prompt.

```sh
multimodal run flux 'A red kite over a grassy field' --seed 42 -o kite.png
```

```sh
curl -fsS http://127.0.0.1:8000/v1/images/generations \
  -H 'Content-Type: application/json' \
  -d '{"model":"flux","prompt":"A red kite over a grassy field","seed":42}' \
  | jq -er .image_b64 | base64 -d > kite.png
```

Add `"stream":true,"preview":true` for a rough preview after each step.

### Image editing

Give a PNG or JPEG and describe the change. The CUDA build accepts up to ten, in order. One over 1024 pixels a side is scaled down, and its edges are cut to multiples of 16.

```sh
multimodal run flux 'Make the kite blue' --in image=kite.png -o blue-kite.png
```

```sh
curl -fsS http://127.0.0.1:8000/v1/images/edits \
  -F model=flux -F image=@kite.png -F prompt='Make the kite blue' \
  | jq -er .image_b64 | base64 -d > blue-kite.png
```

### Layout boxes

Say where things go. The CUDA build accepts boxes with coordinates from 0 to 1, in `[y_min,x_min,y_max,x_max]` order.

```sh
multimodal run flux 'A grassy field' --size 512x512 --set 'boxes=[{"bbox":[0.1,0.1,0.4,0.4],"desc":"red kite"}]' -o layout.png
```

```sh
curl -fsS http://127.0.0.1:8000/v1/images/generations \
  -H 'Content-Type: application/json' \
  -d '{"model":"flux","prompt":"A grassy field","size":"512x512","boxes":[{"bbox":[0.1,0.1,0.4,0.4],"desc":"red kite"}]}' \
  | jq -er .image_b64 | base64 -d > layout.png
```

In Windows PowerShell 5.1, write `\"` for each `"` inside the boxes, and a `desc` without spaces.

### Generation settings

Set these with `--set name=value`, or under the same name in the HTTP request.

| Setting | Values | Default |
| --- | --- | --- |
| `size`, or `width` and `height` | 64 to 1024, multiples of 16. `auto` leaves it to the model | 512x512 |
| `steps` | 1 to 100 | 16 |
| `seed` | 0 or more; -1 picks one | 417 |
| `flow_shift` | 0.01 to 20. Higher spends more steps on the layout, lower on detail | 16 |
| `boxes` | [Layout boxes](#layout-boxes) | none |
| `guidance_scale` | 1, the value this model was made for | 1 |

## Precision and memory

Q8_0 is the default. BF16, F16 and F32 are there too, except on Metal.

| GPU memory at 1024x1024 | `bf16` | `q8_0` | `q4_k` |
| --- | --- | --- | --- |
| NVIDIA | 14.3 GiB | 10 GB | 7.5 GB |
| Radeon RX 7000 and 9000 | 11.9 GiB | 7.8 GB | 5.2 GB |

- With less GPU memory, an NVIDIA card moves parts of the model to main memory (up to about 11 GB in BF16, 6 GB in Q8_0), which is slower. An 8 GB card runs `q8_0`.
- On these Radeon cards, `--offload auto` saves about 1 GB more.
- A 16 GB Mac is enough. Use `flux:q4_k` there to edit at 1024x1024.
- A smaller Mac takes `q4_k` by itself when you name no precision and `q8_0` is not downloaded.

### More memory for faster new prompts

On NVIDIA GPUs, `--offload none` keeps the text encoder on the card. A new prompt is then up to 0.25 seconds faster, for about 6 GB more GPU memory.

```sh
multimodal serve --models flux --offload none
```

Give `multimodal run` the same option to use this server, or it loads a second copy, which can run out of GPU memory.

The option applies to every model of the server, so use it where the server runs only FLUX. On NVIDIA, FLUX refuses a size such as `--offload 8GB`.

## Smaller text encoder

`--text-encoder q4_k` loads a smaller text encoder (`q8_0` too), which saves download and main memory, not GPU memory. Details of the picture can change; with `q8_0` they stay close.

```sh
multimodal run flux:q4_k 'A red kite over a grassy field' --text-encoder q4_k -o kite.png
```

Over HTTP, use the field `text_encoder`.

For text-to-image prompt upsampling, configure an upsampler in a [server built from source](../build.md#development-builds).
