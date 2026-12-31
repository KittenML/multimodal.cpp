# Wan2.1 T2V 1.3B video generation

## Run it

The smaller Wan text-to-video model, run natively on GGML. It makes 832x480 clips and needs less memory than [Wan2.2 TI2V-5B](wan.md). It takes text only, not images.

Pull the model, then start [`multimodal serve`](../server.md) in another terminal for the HTTP example.

```sh
multimodal pull wan2.1-t2v-1.3b
multimodal serve
```

```sh
multimodal run wan2.1-t2v-1.3b 'A cat walks on the grass, realistic style.' --seed 42 -o cat.mp4
```

```sh
curl -fsS http://127.0.0.1:8000/v1/clips \
  -H 'Content-Type: application/json' \
  -d '{"model":"wan2.1-t2v-1.3b","prompt":"A cat walks on the grass, realistic style.","seed":42}' \
  | jq -er .video_b64 | base64 -d > cat.mp4
```

The default clip is 832x480 with 81 frames at 16 fps and 50 steps. On CPUs and Apple silicon it is 416x240 with 17 frames. Prompts are limited to 512 tokens.

### Generation settings

Set any of these with `--set name=value`, or under the same name in the HTTP request. `size`, `steps` and `seed` also have flags of their own.

| Setting | Values | Default |
| --- | --- | --- |
| `size`, or `width` and `height` | each side at least 32 and a multiple of 16, at most 1280 × 720 total pixels | 832x480; 416x240 on CPUs and Apple silicon |
| `num_frames` | 1 to 625, one plus a multiple of 4 | 81; 17 on CPUs and Apple silicon |
| `fps` | 1 to 120 | 16 |
| `steps` | 1 to 250 | 50 |
| `seed` | 0 or more; -1 picks one and reports it | 84037 |
| `guidance_scale` | above 0, up to 100 | 5 |
| `flow_shift` | 0.01 to 20 | 3 |
| `sampler` | `unipc`, `euler` | `unipc` |
| `negative_prompt` | text | the publisher's negative prompt, in English |

Fewer steps or a smaller size are faster but look worse. The publisher recommends 480p: 720p clips of this model are less stable.

## Precision and memory

CPU, CUDA, ROCm and Metal default to mixed weights (F16 transformer and VAE, Q8_0 text encoder). See `multimodal show wan2.1-t2v-1.3b` for all precisions.

For 832 × 480 and 81 frames in mixed precision, the RTX 4090 peaked at 14.8 GiB. The RTX 3060 peaked at 7.3 GiB with phase loading. [Benchmarks](../benchmarks/wan2-1-t2v-1-3b.md) include the step counts and other precisions.

Use `--offload auto` to load weights by phase or `--offload none` to keep them resident. Numeric budgets are unavailable.

On NVIDIA cards of the Ampere generation (RTX 30) and newer, BF16, F16 and quantized weights run fused kernels with 16-bit activations. F32 weights, older cards and other GPUs run standard GGML kernels.

## Convert the weights yourself

The GGUF files come from the publisher's [Wan-AI/Wan2.1-T2V-1.3B](https://huggingface.co/Wan-AI/Wan2.1-T2V-1.3B) checkpoint with [`tools/convert_wan_gguf.py`](../../tools/convert_wan_gguf.py); the umT5 text encoder files are the ones Wan2.2 TI2V-5B uses.
