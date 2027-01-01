# Qwen Image Edit 2511

Qwen Image Edit changes a picture, or puts several pictures into one, as your prompt says.

It is [Qwen/Qwen-Image-Edit-2511](https://huggingface.co/Qwen/Qwen-Image-Edit-2511) (Apache-2.0).

## Models

| Model | Precisions |
| --- | --- |
| `qwen-image-edit-2511` | `bf16`, `f16`, `q8_0`, `q4_k` |

Verified on x86-64 Linux (an NVIDIA A100 with 80 GB, an AMD Radeon RX 7900 XTX with `q8_0` and `q4_k`, and the CPU)
and on an Apple M6 Mac with 16 GB (`q4_k`, Metal and CPU). On that Mac one edit at the default size takes 47 minutes with
Metal.

## Run it

```sh
multimodal pull qwen-image-edit-2511
multimodal serve
```

CLI:

```sh
multimodal run qwen-image-edit-2511 'Replace the background with a sunny beach' --in image=person.png -o beach.png
```

With several pictures, name them by their order in the prompt:

```sh
multimodal run qwen-image-edit-2511 'The woman from picture 1 holds the cat from picture 2' \
  --in image=person.png --in image=cat.png -o both.png
```

HTTP, base64 in JSON or files in a form, as the OpenAI SDK sends them:

```sh
curl -fsS http://127.0.0.1:8000/v1/images/edits \
  -F model=qwen-image-edit-2511 -F prompt='Turn this photo into a watercolor painting' -F image=@photo.png \
  | jq -er .image_b64 | base64 -d > painting.png
```

## Settings

| Setting | Default | Meaning |
| --- | --- | --- |
| `size`, `width`, `height` | from the last picture | about a megapixel in its shape; multiples of 16, at most 2048x2048 in all |
| `steps` | 40 | denoising steps |
| `guidance_scale` | 4 | the publisher's `true_cfg_scale`; 1 or less runs without guidance, twice as fast |
| `negative_prompt` | one space | used with guidance |
| `seed` | 42 | same seed, same picture (not the same noise as PyTorch); -1 draws one |
| `sigmas` | unset | custom noise levels before the schedule shift |

Up to 10 pictures. The prompt is never cut: a request whose prompt and pictures are too long is refused.
Masks are not supported.

## Memory

An NVIDIA card with less free memory than the model needs runs it too: transformer layers that do not fit wait in system
memory and are copied in while they run. It is slower. On AMD the transformer has to fit on the card: with 24 GB, use
`q8_0` or `q4_k`.
