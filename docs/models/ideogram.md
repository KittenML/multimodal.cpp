# Ideogram 4.6 dev image generation

The weights are **not open source**. They are under the [Ideogram Non-Commercial Model Agreement](../licences.md#ideogram-46): read it first, and do not offer the model as a hosted service.

## Run it

Pull the model, then start [`multimodal serve`](../server.md) in another terminal for the HTTP examples.

```sh
multimodal pull ideogram-4.6-dev
multimodal serve
```

The HTTP examples use `jq` to extract PNGs.

### Text to image

```sh
multimodal run ideogram-4.6-dev 'A red fox in fresh snow at sunrise' -o fox.png
```

```sh
curl -fsS http://127.0.0.1:8000/v1/images/generations \
  -H 'Content-Type: application/json' \
  -d '{"model":"ideogram-4.6-dev","prompt":"A red fox in fresh snow at sunrise"}' \
  | jq -er .image_b64 | base64 -d > fox.png
```

The model draws best from the publisher's [JSON caption](https://github.com/ideogram-oss/ideogram4.6/blob/main/docs/prompting.md). Write it yourself and pass it as the prompt: a plain prompt is used as it is.

### Image editing

Give one to ten pictures and say what to change.

```sh
multimodal run ideogram-4.6-dev 'Make the hat bright red' --in image=wizard.png -o red-hat.png
```

```sh
curl -fsS http://127.0.0.1:8000/v1/images/edits \
  -F model=ideogram-4.6-dev -F prompt='Make the hat bright red' -F image=@wizard.png \
  | jq -er .image_b64 | base64 -d > red-hat.png
```

### Generation settings

Set these with `--set name=value`, or under the same name in the HTTP request.

| Setting | What it does | Default |
|---|---|---|
| `size`, or `width` and `height` | 256 to 4096, multiples of 16 | 1024x1024, or the size of the first picture |
| `steps` | Denoising steps, 1 to 100 | 12 |
| `seed` | Same seed, same picture; -1 picks one | 42 |
| `n` (`-n`) | Up to ten pictures, each with the next seed | 1 |
| `snapback` | Puts back the parts of the first picture that the edit did not change | true |
| `mu`, `std`, `alpha` | The publisher's noise schedule | 1.25, 2.25, 0.25 |

The publisher's script can also screen prompts and pictures for safety. Multimodal.cpp does not: the agreement makes you responsible for suitable safety measures.

## Precision and memory

`bf16` is the default. Choose another with a suffix, such as `ideogram-4.6-dev:q4_k`.

| Precision | Download | GPU memory at 1024x1024 | Smallest card |
|---|---|---|---|
| `bf16` | 34 GB | 19.7 GiB | 24 GB |
| `q8_0` | 26 GB | 11.8 GiB | 24 GB; 12 GB at 512x512 |
| `fp8` | 25 GB | 11.1 GiB | 12 GB |
| `q4_k` | 21 GB | 20.5 GiB, or less on a smaller card | 12 GB; 8 GB at 512x512 |

- The text encoder also needs 14 GB of free main memory on a smaller card. `--text-encoder q8_0` or `q4_k` loads a smaller one, which changes the pictures, `q4_k` more than `q8_0`.
- A 16 GB Mac or a 12 GB phone needs `q4_k` for both. On the phone, add `--size 256x256`.

```sh
multimodal run ideogram-4.6-dev:q4_k --text-encoder q4_k 'A red fox in fresh snow at sunrise' -o fox.png
```

- A 24 GB card runs out of memory above 2048x1536: scale large photos down before you edit them.
- A picture over 4096 a side is scaled down.
- There is no inpainting mask, LoRA or guidance. A seed gives another picture than in PyTorch.
- It runs on NVIDIA, AMD (ROCm), CPUs, Apple silicon and Android, not on an iPhone. It is not verified on Windows.
