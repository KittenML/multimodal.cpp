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

Without settings you get a 5 second clip (81 frames at 16 fps) with 40 steps; a CPU defaults to 17 frames and Apple silicon to 33. This is a large model: expect long runs. On a CPU the default clip takes hours; raise the 4 hour request timeout with `MULTIMODAL_REQUEST_TIMEOUT` (see [the CLI page](../cli.md)), or ask for a smaller clip. It reads at most 512 tokens of a prompt and ignores the rest.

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

CPU and CUDA default to mixed weights (F16 transformers and VAE with a Q8_0 text encoder); ROCm and Apple silicon default to `q8_0`. `bf16` and `f16` are also available; see `multimodal show wan2.2-t2v-a14b`. Each of the two transformer files is 14.4 GiB (`q8_0`) or 26.6 GiB (`bf16`, `f16`). A Mac needs 32 GB or more. iPhone is not supported: the weights do not fit on it.

The two transformers take turns. When a part of the model does not fit the graphics card, its blocks wait in system memory and are copied in while it runs, on NVIDIA and AMD cards, with no setting needed. That needs system memory for the weights and is slower than a card that holds them. `--offload none` turns it off, and `--offload SIZE` sets a budget.

## Convert the weights yourself

The GGUF files come from the publisher's [Wan-AI/Wan2.2-T2V-A14B](https://huggingface.co/Wan-AI/Wan2.2-T2V-A14B) checkpoint with [`tools/convert_wan_gguf.py`](../../tools/convert_wan_gguf.py); the umT5 text encoder files are the ones Wan2.2 TI2V-5B uses, and the VAE and tokenizer are the ones Wan2.1 T2V 1.3B uses.
