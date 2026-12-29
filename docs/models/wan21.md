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

Without settings you get a 5 second clip (81 frames at 16 fps) with 50 steps; CPUs and Apple silicon default to 33 frames. CPUs are far slower than a GPU. The model reads at most 512 tokens of a prompt and ignores the rest.

### Generation settings

Set any of these with `--set name=value`, or under the same name in the HTTP request. `size`, `steps` and `seed` also have flags of their own.

| Setting | Values | Default |
| --- | --- | --- |
| `size`, or `width` and `height` | multiples of 16, at most 1280x720 pixels | 832x480 |
| `num_frames` | 1 to 625, one plus a multiple of 4 | 81; 33 on CPUs and Apple silicon |
| `fps` | 1 to 120 | 16 |
| `steps` | 1 to 250 | 50 |
| `seed` | 0 or more; -1 picks one and reports it | 84037 |
| `guidance_scale` | above 0, up to 100 | 5 |
| `flow_shift` | 0.01 to 20 | 3 |
| `sampler` | `unipc`, `euler` | `unipc` |
| `negative_prompt` | text | the publisher's negative prompt, in English |

Fewer steps or a smaller size are faster but look worse. The publisher recommends 480p: 720p clips of this model are less stable.

## Precision and memory

CPU, CUDA and ROCm default to mixed weights: an F16 transformer and VAE with a Q8_0 text encoder. `bf16`, `f16`, `f32`, `q8_0` and `q4_k` are also available; see `multimodal show wan2.1-t2v-1.3b`.

Graphics memory for the default 832x480, 81-frame clip on an RTX 4090:

| Precision | Peak graphics memory |
| --- | --- |
| `mixed` (default) | 14.8 GiB |
| `bf16` | 18.8 GiB |
| `f16` | 18.9 GiB |
| `f32` | 17.7 GiB |
| `q8_0` | 13.6 GiB |
| `q4_k` | 10.8 GiB |

On an AMD card the default needs 15.4 GiB, so it fits a 16 GB card. A 12 GB card (RTX 3060) runs the default in 7.3 GiB, because each part of the model is then loaded only while it runs. `f32` does not fit a 12 GB card.

On NVIDIA cards of the Ampere generation (RTX 30) and newer, BF16, F16 and quantized weights run fused kernels with 16-bit activations. F32 weights, older cards and other GPUs run standard GGML kernels. On NVIDIA cards older than the RTX 30 series, GGML's attention loses accuracy over long clips, so an 81-frame clip differs more from the publisher's.

## Convert the weights yourself

The GGUF files come from the publisher's [Wan-AI/Wan2.1-T2V-1.3B](https://huggingface.co/Wan-AI/Wan2.1-T2V-1.3B) checkpoint with [`tools/convert_wan_gguf.py`](../../tools/convert_wan_gguf.py); the umT5 text encoder files are the ones Wan2.2 TI2V-5B uses.
