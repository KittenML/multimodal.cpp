# Wan2.2 T2V A14B video generation

## Run it

The large Wan2.2 text-to-video model, run natively on GGML. It has two 14B transformers: one makes the first, noisy part of the schedule and the other finishes the clip. It takes text only, not images; for a smaller model that also takes a picture, see [Wan2.2 TI2V-5B](wan.md).

Pull the model, then start [`multimodal serve`](../server.md) in another terminal for the HTTP example.

```sh
multimodal pull wan2.2-t2v-a14b
multimodal serve
```

```sh
multimodal run wan2.2-t2v-a14b 'A cat walks on the grass, realistic style.' --seed 42 -o cat.mp4
```

```sh
curl -fsS http://127.0.0.1:8000/v1/clips \
  -H 'Content-Type: application/json' \
  -d '{"model":"wan2.2-t2v-a14b","prompt":"A cat walks on the grass, realistic style.","seed":42}' \
  | jq -er .video_b64 | base64 -d > cat.mp4
```

Without settings you get a 5 second clip (81 frames at 16 fps) with 40 steps. The CPU defaults to 17 frames and Metal to 33. On a CPU the default clip takes hours. Raise the 4 hour request timeout with `MULTIMODAL_REQUEST_TIMEOUT` (see [the CLI page](../cli.md)), or ask for a shorter clip. The first frame can show blocks at 416x240. It reads at most 512 tokens of a prompt and ignores the rest.

### Generation settings

Set any of these with `--set name=value`, or under the same name in the HTTP request. `size`, `steps` and `seed` also have flags of their own.

| Setting | Values | Default |
| --- | --- | --- |
| `size`, or `width` and `height` | multiples of 16, at most 1280x720 pixels | 832x480 |
| `num_frames` | 1 to 625, one plus a multiple of 4 | 81; 17 on a CPU, 33 on Apple silicon |
| `fps` | 1 to 120 | 16 |
| `steps` | 1 to 250 | 40 |
| `seed` | 0 or more; -1 picks one and reports it | 84037 |
| `guidance_scale` | above 0, up to 100; the first (high-noise) transformer | 4 |
| `guidance_scale_2` | above 0, up to 100; the second (low-noise) transformer | 3 |
| `boundary_ratio` | 0 to 1: the first transformer runs while the time step is at least this share of 1000 | 0.875 |
| `flow_shift` | 0.01 to 20 | 12 |
| `sampler` | `unipc`, `euler` | `unipc` |
| `negative_prompt` | text | the publisher's negative prompt, in Chinese |

## Precision and memory

CPU and CUDA default to mixed weights (F16 transformers and VAE with a Q8_0 text encoder); ROCm and Apple silicon default to `q8_0`. `bf16` and `f16` are also available; see `multimodal show wan2.2-t2v-a14b`. Each of the two transformer files is 14.4 GiB (`q8_0`) or 26.6 GiB (`bf16`, `f16`). iPhone is unsupported. The runner could not map the 5.6 GiB Q8_0 text encoder under the iPhone 17 Pro's 3.3 GiB app limit.

The two transformers take turns. NVIDIA and AMD cards can keep some blocks in system memory and copy them in as needed. On AMD under WSL2, use `q8_0` if generation stalls. `--offload SIZE` sets the model's GPU memory target. Device-wide usage can exceed it. On a Radeon RX 7900 XTX, runs with mixed weights and an `18000MiB` target have both completed and timed out. `--offload none` keeps all model components resident.

## Convert the weights yourself

The GGUF files come from the publisher's [Wan-AI/Wan2.2-T2V-A14B](https://huggingface.co/Wan-AI/Wan2.2-T2V-A14B) checkpoint with [`tools/convert_wan_gguf.py`](../../tools/convert_wan_gguf.py); the umT5 text encoder files are the ones Wan2.2 TI2V-5B uses, and the VAE and tokenizer are the ones Wan2.1 T2V 1.3B uses.
