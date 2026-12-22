# Wan2.2 TI2V-5B

## Run it

Wan generates a buffered MP4 through [edge-dit.cpp](https://github.com/THU-MIG/edge-dit.cpp). Experimental Q4 clips on Apple and phones missed visual checks.

Pull the model, then start [`multimodal serve`](../server.md) in another terminal for the HTTP examples.

```sh
multimodal pull wan2.2-ti2v-5b
multimodal serve
```

The HTTP examples use `jq` to extract MP4s.

### Text to video

Describe a scene and its motion to generate a video. Without settings you get 49 frames (2 seconds) at 512x320 with 20 steps on NVIDIA and AMD cards. On CPUs and Apple silicon, which are far slower, you get 9 frames. Fewer steps are faster but look worse: with 6 steps the picture is blurred. Wan reads at most 512 tokens of a prompt, about 370 English words, and ignores the rest.

```sh
multimodal run wan2.2-ti2v-5b 'A red kite sways over a grassy field' --size 512x320 --set frames=9 --set fps=24 --steps 20 --seed 42 -o kite.mp4
```

```sh
curl -fsS http://127.0.0.1:8000/v1/clips \
  -H 'Content-Type: application/json' \
  -d '{"model":"wan2.2-ti2v-5b","prompt":"A red kite sways over a grassy field","size":"512x320","num_frames":9,"fps":24,"steps":20,"seed":42}' \
  | jq -er .video_b64 | base64 -d > kite.mp4
```

### Image to video

Use a PNG named `first.png` to guide the first frame on CUDA or ROCm.

```sh
multimodal run wan2.2-ti2v-5b 'A red kite sways over a grassy field' --size 512x320 --set frames=9 --set fps=24 --steps 20 --seed 42 --in image=first.png -o guided.mp4
```

```bash
jq -n --rawfile ref1 <(base64 < first.png | tr -d '\n') \
  '{"model":"wan2.2-ti2v-5b","prompt":"A red kite sways over a grassy field","size":"512x320","num_frames":9,"fps":24,"steps":20,"seed":42,"image":$ref1}' \
  | curl -fsS http://127.0.0.1:8000/v1/clips \
  -H 'Content-Type: application/json' --data-binary @- \
  | jq -er .video_b64 | base64 -d > guided.mp4
```

### Flow shift

Set `flow_shift` to adjust the denoising schedule.

```sh
multimodal run wan2.2-ti2v-5b 'A red kite sways over a grassy field' --size 512x320 --set frames=9 --set fps=24 --steps 20 --seed 42 --set flow_shift=3 -o flow-shift.mp4
```

```sh
curl -fsS http://127.0.0.1:8000/v1/clips \
  -H 'Content-Type: application/json' \
  -d '{"model":"wan2.2-ti2v-5b","prompt":"A red kite sways over a grassy field","size":"512x320","num_frames":9,"fps":24,"steps":20,"seed":42,"flow_shift":3}' \
  | jq -er .video_b64 | base64 -d > flow-shift.mp4
```

## Precision and memory

CPU, CUDA and ROCm default to mixed F16 and Q8_0 weights, with an estimated 24 GB memory budget. Metal defaults to Q4_K, with an estimated 8.6 GB of unified memory. The BF16 pack takes about 23 GB of disk. BF16 used about 18 GB of CUDA device memory and 16 GB on ROCm. See `multimodal show wan2.2-ti2v-5b` for available precisions and [Build from source](../build.md#development-builds) for development builds.

On ROCm, the video build adds switches that you set in the server's environment. `ED_BF16_ACT_ROUND=1` stores activations at BF16 precision, as the PyTorch pipeline does. `ED_ATTN_BF16_GEMM=1` also computes attention in BF16 with F32 accumulation, as PyTorch does, but runs slower than the default attention. On Instinct GPUs, `ED_BF16_GEMM_F32_OUT=1 ED_HIP_BLASLT=1` makes BF16 matrix products faster. Leave both off on Radeon RX 7000 GPUs, where they are about 2.5 times slower.
