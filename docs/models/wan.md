# Wan2.2 TI2V-5B video generation

## Run it

Wan generates a buffered MP4 through [edge-dit.cpp](https://github.com/THU-MIG/edge-dit.cpp). Experimental Q4 clips on Apple and phones missed visual checks.

Pull the model, then start [`multimodal serve`](../server.md) in another terminal for the HTTP examples.

```sh
multimodal pull wan2.2-ti2v-5b
multimodal serve
```

The HTTP examples use `jq` to extract MP4s.

### Text to video

Describe a scene and its motion to generate a video. Without settings you get a clip at 768x448 with 20 steps of the UniPC sampler, guidance 5 and flow shift 5: 49 frames (2 seconds) on NVIDIA and AMD cards, 25 frames (1 second) on CPUs and Apple silicon. Both are far slower: that second of video took 39 minutes on an 8-core Ryzen 7 5700X and 9 minutes on a 16 GB Apple M6, which writes to swap because the model does not fit into its memory. Fewer steps or a smaller size are faster but look worse. Wan reads at most 512 tokens of a prompt, about 370 English words, and ignores the rest. A few sentences about the scene, the light and the camera work better than one line: with short prompts, some bright outdoor clips came out over-bright or drawn like a cartoon in our tests.

```sh
multimodal run wan2.2-ti2v-5b 'A red paper kite with a long ribbon tail sways in a deep blue sky above a wide grassy field. Realistic documentary footage, natural colours, soft light.' --seed 42 -o kite.mp4
```

```sh
curl -fsS http://127.0.0.1:8000/v1/clips \
  -H 'Content-Type: application/json' \
  -d '{"model":"wan2.2-ti2v-5b","prompt":"A red paper kite with a long ribbon tail sways in a deep blue sky above a wide grassy field. Realistic documentary footage, natural colours, soft light.","seed":42}' \
  | jq -er .video_b64 | base64 -d > kite.mp4
```

On the local Video page, select **Show rough preview frame while generating** for the next clip. For the HTTP example above, add `"stream":true,"preview":true` and read the events instead of piping them to `jq`. Each step includes a small PNG of the approximate middle frame in `preview_b64`. This works for text to video only.

### Image to video

Use a PNG or JPEG, here `first.png`, to guide the first frame on CUDA or ROCm.

```sh
multimodal run wan2.2-ti2v-5b 'A red paper kite with a long ribbon tail sways in a deep blue sky above a wide grassy field. Realistic documentary footage, natural colours, soft light.' --seed 42 --in image=first.png -o guided.mp4
```

```bash
jq -n --rawfile ref1 <(base64 < first.png | tr -d '\n') \
  '{"model":"wan2.2-ti2v-5b","prompt":"A red paper kite with a long ribbon tail sways in a deep blue sky above a wide grassy field. Realistic documentary footage, natural colours, soft light.","seed":42,"image":$ref1}' \
  | curl -fsS http://127.0.0.1:8000/v1/clips \
  -H 'Content-Type: application/json' --data-binary @- \
  | jq -er .video_b64 | base64 -d > guided.mp4
```

### Flow shift

Set `flow_shift` to adjust the denoising schedule. The default is 5, the value of the model's publisher. With 3, some of our test clips had dark blocks in a clear sky.

```sh
multimodal run wan2.2-ti2v-5b 'A red paper kite with a long ribbon tail sways in a deep blue sky above a wide grassy field. Realistic documentary footage, natural colours, soft light.' --seed 42 --set flow_shift=7 -o flow-shift.mp4
```

```sh
curl -fsS http://127.0.0.1:8000/v1/clips \
  -H 'Content-Type: application/json' \
  -d '{"model":"wan2.2-ti2v-5b","prompt":"A red paper kite with a long ribbon tail sways in a deep blue sky above a wide grassy field. Realistic documentary footage, natural colours, soft light.","seed":42,"flow_shift":7}' \
  | jq -er .video_b64 | base64 -d > flow-shift.mp4
```

### Sampler

Wan denoises with UniPC, the sampler of the model's published pipeline. `sampler=euler` takes Euler steps instead; both take the same time per step. At 20 steps Euler's clips of bright outdoor scenes came out washed out, in neon colours, in our tests; UniPC keeps more colour and detail there.

```sh
multimodal run wan2.2-ti2v-5b 'A red paper kite with a long ribbon tail sways in a deep blue sky above a wide grassy field. Realistic documentary footage, natural colours, soft light.' --seed 42 --set sampler=euler -o euler.mp4
```

```sh
curl -fsS http://127.0.0.1:8000/v1/clips \
  -H 'Content-Type: application/json' \
  -d '{"model":"wan2.2-ti2v-5b","prompt":"A red paper kite with a long ribbon tail sways in a deep blue sky above a wide grassy field. Realistic documentary footage, natural colours, soft light.","seed":42,"sampler":"euler"}' \
  | jq -er .video_b64 | base64 -d > euler.mp4
```

### Generation settings

Set any of these with `--set name=value`, or under the same name in the HTTP request. `size`, `steps` and `seed` also have flags of their own.

| Setting | Values | Default |
| --- | --- | --- |
| `size`, or `width` and `height` | 32 to 4096, multiples of 32, up to 4096x2304, 3072x3072 or 2304x4096 | 768x448 |
| `num_frames` | 1 to 625, one plus a multiple of 4 | 49; 25 on CPUs and Apple silicon |
| `fps` | 1 to 120 | 24 |
| `steps` | 1 to 250 | 20 |
| `seed` | 0 or more; -1 picks one and reports it | 84037 |
| `guidance_scale` | above 0, up to 100 | 5 |
| `flow_shift` | 0.01 to 20 | 5 |
| `sampler` | `unipc`, `euler` | `unipc` |
| `negative_prompt` | text | `text, subtitles, distorted shapes, frozen motion, clipping` |

Ask for at least 25 frames. With 5 to 21 frames the model often returns coloured noise, and more steps do not help; a single frame works. Sizes below 768x448 are faster but can show dark blocks in plain areas such as a clear sky: now and then at 640x384, often at 512x320. With a first image, short clips keep the picture but can get wrong colours or blocks.

```sh
multimodal run wan2.2-ti2v-5b 'A red paper kite with a long ribbon tail sways in a deep blue sky above a wide grassy field. Realistic documentary footage, natural colours, soft light.' --size 640x384 --set num_frames=49 --set fps=24 --steps 20 --seed -1 --set guidance_scale=5 --set flow_shift=5 --set 'negative_prompt=text, subtitles, distorted shapes, frozen motion, clipping' -o settings.mp4
```

```sh
curl -fsS http://127.0.0.1:8000/v1/clips \
  -H 'Content-Type: application/json' \
  -d '{"model":"wan2.2-ti2v-5b","prompt":"A red paper kite with a long ribbon tail sways in a deep blue sky above a wide grassy field. Realistic documentary footage, natural colours, soft light.","size":"640x384","num_frames":49,"fps":24,"steps":20,"seed":-1,"guidance_scale":5,"flow_shift":5,"negative_prompt":"text, subtitles, distorted shapes, frozen motion, clipping"}' \
  | jq -er .video_b64 | base64 -d > settings.mp4
```

## Precision and memory

CPU, CUDA and ROCm default to mixed F16 and Q8_0 weights, with an estimated 24 GB memory budget. Metal defaults to Q4_K, with an estimated 8.6 GB of unified memory. The BF16 pack takes about 23 GB of disk. At 768x448 and 49 frames, a 24 GB card uses about 22 GB with the default weights and 17 GB with BF16. See `multimodal show wan2.2-ti2v-5b` for available precisions and [Build from source](../build.md#development-builds) for development builds.

On Linux and Windows CPUs, the default, BF16 and F16 weights decode a clip of up to 25 frames, with frames of up to 768x448 pixels, whole instead of in overlapping tiles, which is faster. Longer or larger clips, F32 weights and smaller weights, such as `q8_0`, are decoded in tiles to keep memory low. A server config that does not set `stage_weights`, or that changes `vae_tile_size`, also keeps tiles.

On ROCm, the video build adds switches that you set in the server's environment. `ED_BF16_ACT_ROUND=1` stores activations at BF16 precision, as the PyTorch pipeline does. `ED_ATTN_BF16_GEMM=1` also computes attention in BF16 with F32 accumulation, as PyTorch does, but runs slower than the default attention. On Instinct GPUs, `ED_BF16_GEMM_F32_OUT=1 ED_HIP_BLASLT=1` makes BF16 matrix products faster. Leave both off on Radeon RX 7000 GPUs, where they are about 2.5 times slower.
