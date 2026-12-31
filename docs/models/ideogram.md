# Ideogram 4.6 dev image generation

Ideogram 4.6 dev makes pictures from text and edits them by instruction.

The weights are **not open source**: they are under the [Ideogram Non-Commercial Model Agreement](../licences.md#ideogram-46). Read it before you use the model, and do not offer it as a hosted service.

## Models

The model is [ideogram-ai/Ideogram-4.6-dev](https://huggingface.co/ideogram-ai/Ideogram-4.6-dev).

| Model | Precisions |
| --- | --- |
| `ideogram-4.6-dev` | `bf16`, `fp8`, `q8_0`, `q4_k` |

| Verified on | Notes |
| --- | --- |
| NVIDIA RTX 4090, RTX 3060 (12 GB), RTX 4060 Ti (8 GB) | |
| AMD Radeon RX 7900 XTX | |
| Linux x86-64 and ARM64 CPUs | |
| 16 GB M6 Mac | with `q4_k` and `--text-encoder q4_k` |
| 12 GB Galaxy S25 | with `q4_k` and `--text-encoder q4_k` |

- It has not yet been run on Windows.
- It does not run on an iPhone: the app cannot map the transformer and the text encoder together, even with both at `q4_k`.

## Run it

```sh
multimodal pull ideogram-4.6-dev
multimodal serve
```

CLI:

```sh
multimodal run ideogram-4.6-dev 'A red fox in fresh snow at sunrise' --size 1024x1024 --seed 42 -o fox.png
```

HTTP:

```sh
curl -fsS http://127.0.0.1:8000/v1/images/generations \
  -H 'Content-Type: application/json' \
  -d '{"model":"ideogram-4.6-dev","prompt":"A red fox in fresh snow at sunrise","size":"1024x1024","seed":42}' \
  | jq -er .image_b64 | base64 -d > fox.png
```

A 16 GB Mac needs `--text-encoder q4_k`: the default BF16 text encoder does not fit.

```sh
multimodal pull ideogram-4.6-dev:q4_k --text-encoder q4_k
multimodal run ideogram-4.6-dev:q4_k --text-encoder q4_k 'A red fox in fresh snow at sunrise' --size 1024x1024 --seed 42 -o fox.png
```

### Editing

Give one to ten pictures and say what to change.

CLI:

```sh
multimodal run ideogram-4.6-dev 'Make the hat bright red' --in image=wizard.png -o red-hat.png
```

HTTP:

```sh
curl -fsS http://127.0.0.1:8000/v1/images/edits \
  -F model=ideogram-4.6-dev -F prompt='Make the hat bright red' -F image=@wizard.png \
  | jq -er .image_b64 | base64 -d > red-hat.png
```

- Without a size the result keeps the first picture's, as the publisher does. A picture over 4096 on a side is scaled down to fit.
- When the result has the size of the first picture, the parts the edit did not change are restored from it (`snapback`, the publisher's default).
- With `bf16` on a 24 GB card, 2048x1536 works for a new picture and for an edit.
- A 2048x2048 picture, or editing a 3072x2048 one at any size, runs out of graphics memory: scale large photos down first.

## Settings

| Setting | Default | Meaning |
|---|---|---|
| `size`, `width`, `height` | 1024, or the first picture's | 256 to 4096, multiples of 16 |
| `steps` | 12 | denoising steps |
| `seed` | 42 | same seed, same picture; -1 draws one |
| `n` (`-n`) | 1 | up to ten pictures of one prompt, each with the next seed |
| `mu`, `std`, `alpha` | 1.25, 2.25, 0.25 | the publisher's noise schedule |
| `snapback` | true | restore what an edit did not change |

## Precision and memory

Peak graphics memory on an RTX 4090 at 1024x1024:

| Precision | Transformer file | Peak |
|---|---|---|
| `bf16` | 17.3 GiB | 19.7 GiB |
| `fp8` | 8.7 GiB | 11.1 GiB |
| `q8_0` | 9.4 GiB | 11.8 GiB |
| `q4_k` | 5.3 GiB | 20.5 GiB |

- The text encoder is `bf16` whatever the transformer's precision (14.1 GiB).
- When it does not fit beside the transformer, it is streamed from system memory, which needs that much free RAM.
- `q4_k` peaks higher than `q8_0` on a 24 GB card because everything fits on it, so nothing is streamed.
- `--text-encoder q8_0` or `q4_k` loads a smaller encoder, which changes the pictures, `q4_k` more than `q8_0`.

The transformer itself stays on the card whole, so a smaller card takes only the smaller files:

| Graphics memory | 512x512 | 1024x1024 |
|---|---|---|
| 24 GB | every precision | every precision |
| 12 GB (RTX 3060) | `fp8`, `q8_0`, `q4_k` | `fp8`, `q4_k` |
| 8 GB (RTX 4060 Ti) | `q4_k` | none |

stable-diffusion.cpp also streams the transformer and runs every precision on the 12 GB card.

## Ideogram notes

### Differences from the publisher's script

- **No prompt expansion.** The publisher's `run_inference.py` rewrites a plain prompt into a structured JSON caption with another language model ("magic prompt") before drawing, which gives better pictures. This engine feeds your prompt to the model as written. You can write the [JSON caption](https://github.com/ideogram-oss/ideogram4.6/blob/main/docs/prompting.md) yourself and pass it as the prompt.
- **No safety screening.** The publisher's script can screen prompts and pictures with a hosted moderation service; this engine does not. The agreement makes you responsible for suitable safety measures.
- A seed draws a different picture than in PyTorch: the starting noise is not the same.
- There is no inpainting mask, LoRA or guidance.

### Matrix sums and FP8

- On GeForce RTX 30, 40 and 50 cards the `bf16` and `fp8` matrix products add their sums in F16 with every input row scaled. This is faster and keeps the pictures about as close to the publisher's as F32 sums do.
- `fp8` is the publisher's [FP8 release](https://huggingface.co/ideogram-ai/Ideogram-4.6-dev-fp8); the other precisions are made from the `bf16` weights.
- `q4_k` pictures are good but their composition differs from `bf16`'s.
