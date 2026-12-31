# Wan2.2 TI2V-5B video generation

## Run it

Pull the model, then start [`multimodal serve`](../server.md) in another terminal for the HTTP examples.

```sh
multimodal pull wan2.2-ti2v-5b
multimodal serve
```

The HTTP examples use `jq` to extract MP4s.

### Text to video

Describe the scene, its motion, the light and the camera. A few sentences work better than one line. Words past about 370 are ignored.

```sh
multimodal run wan2.2-ti2v-5b 'A red paper kite with a long ribbon tail sways in a deep blue sky above a wide grassy field. Realistic documentary footage, natural colours, soft light.' --seed 42 -o kite.mp4
```

```sh
curl -fsS http://127.0.0.1:8000/v1/clips \
  -H 'Content-Type: application/json' \
  -d '{"model":"wan2.2-ti2v-5b","prompt":"A red paper kite with a long ribbon tail sways in a deep blue sky above a wide grassy field. Realistic documentary footage, natural colours, soft light.","seed":42}' \
  | jq -er .video_b64 | base64 -d > kite.mp4
```

Add `"stream":true,"preview":true` for a rough preview after each step, for text to video only.

### Image to video

Use a PNG or JPEG, here `first.png`, to guide the first frame on CUDA or ROCm.

```sh
multimodal run wan2.2-ti2v-5b 'A red paper kite sways in a deep blue sky above a wide grassy field. Realistic documentary footage, soft light.' --in image=first.png -o guided.mp4
```

```bash
jq -n --rawfile ref1 <(base64 < first.png | tr -d '\n') \
  '{"model":"wan2.2-ti2v-5b","prompt":"A red paper kite sways in a deep blue sky above a wide grassy field. Realistic documentary footage, soft light.","image":$ref1}' \
  | curl -fsS http://127.0.0.1:8000/v1/clips \
  -H 'Content-Type: application/json' --data-binary @- \
  | jq -er .video_b64 | base64 -d > guided.mp4
```

### Generation settings

Set these with `--set name=value`, or under the same name in the HTTP request.

```sh
multimodal run wan2.2-ti2v-5b 'A red paper kite sways in a deep blue sky above a wide grassy field. Realistic documentary footage, soft light.' --set flow_shift=7 --set sampler=euler -o settings.mp4
```

| Setting | Values | Default |
| --- | --- | --- |
| `size`, or `width` and `height` | 32 to 4096, multiples of 32, up to 4096x2304, 3072x3072 or 2304x4096. Below 768x448, plain areas can show dark blocks | 768x448 |
| `num_frames` | One plus a multiple of 4, up to 625. Use at least 25: 5 to 21 are often coloured noise, though 1 works | 49; 25 on CPUs and Apple silicon |
| `fps` | 1 to 120 | 24 |
| `steps` | 1 to 250 | 20 |
| `seed` | 0 or more; -1 picks one | 84037 |
| `guidance_scale` | Above 0, up to 100 | 5 |
| `flow_shift` | 0.01 to 20. Changes the denoising schedule. 3 can leave dark blocks in a clear sky | 5 |
| `sampler` | `unipc`, `euler`. UniPC keeps more colour and detail | `unipc` |
| `negative_prompt` | What to avoid | `text, subtitles, distorted shapes, frozen motion, clipping` |

## Precision and memory

CPUs, CUDA and ROCm default to `mixed` weights (F16 and Q8_0), and Metal to `q4_k`. See `multimodal show wan2.2-ti2v-5b` for the other precisions.

| Weights | Download | Memory at 768x448 and 49 frames |
| --- | --- | --- |
| `mixed` | 17.5 GB | 22 GB on a 24 GB card |
| `bf16` | 23 GB | 17 GB on a 24 GB card |
| `q4_k` | 9.4 GB | about 8.6 GB on Apple silicon |

A CPU or a Mac takes many minutes for one second of video, and a 16 GB Mac swaps. Fewer steps or a smaller size are faster but look worse. With a first picture, short clips can get wrong colours or blocks. `q4_k` clips on Apple silicon and phones are experimental: they look worse.

On AMD Instinct GPUs, start the server with `ED_BF16_GEMM_F32_OUT=1 ED_HIP_BLASLT=1` for faster `bf16`. Do not set them on Radeon cards. To compute more like PyTorch, set `ED_BF16_ACT_ROUND=1` and the slower `ED_ATTN_BF16_GEMM=1`.

[Build from source](../build.md#development-builds)
