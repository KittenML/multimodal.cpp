# LTX-2.5

## Run it

LTX generates a buffered MP4 through [edge-dit.cpp](https://github.com/THU-MIG/edge-dit.cpp). The [publisher checkpoint](https://huggingface.co/Lightricks/LTX-2.5) requires Hugging Face approval.

Pull the model, then start [`multimodal serve`](../server.md) in another terminal for the HTTP examples.

```sh
multimodal pull ltx-2.5:q4_k
multimodal serve
```

The HTTP examples use `jq` to extract MP4s.

### Text to video

Describe a scene and how it moves.

```sh
multimodal run ltx-2.5:q4_k 'A red kite sways over a grassy field' -o kite.mp4
```

```sh
curl -fsS http://127.0.0.1:8000/v1/clips \
  -H 'Content-Type: application/json' \
  -d '{"model":"ltx-2.5:q4_k","prompt":"A red kite sways over a grassy field"}' \
  | jq -er .video_b64 | base64 -d > kite.mp4
```

### Image to video

Save a PNG as `day.png` to guide the first frame.

```sh
multimodal run ltx-2.5:q4_k 'A red kite sways over a grassy field' --in image=day.png -o guided.mp4
```

```bash
jq -n --rawfile ref1 <(base64 < day.png | tr -d '\n') \
  '{"model":"ltx-2.5:q4_k","prompt":"A red kite sways over a grassy field","image":$ref1}' \
  | curl -fsS http://127.0.0.1:8000/v1/clips \
  -H 'Content-Type: application/json' --data-binary @- \
  | jq -er .video_b64 | base64 -d > guided.mp4
```

### Last-frame guidance

Save a PNG as `night.png` to guide the last frame. Pair it with `day.png` to guide both ends of the clip.

```sh
multimodal run ltx-2.5:q4_k 'A red kite sways over a grassy field' --in image=day.png --in end_image=night.png -o two-frames.mp4
```

```bash
jq -n --rawfile ref1 <(base64 < day.png | tr -d '\n') --rawfile ref2 <(base64 < night.png | tr -d '\n') \
  '{"model":"ltx-2.5:q4_k","prompt":"A red kite sways over a grassy field","image":$ref1,"end_image":$ref2}' \
  | curl -fsS http://127.0.0.1:8000/v1/clips \
  -H 'Content-Type: application/json' --data-binary @- \
  | jq -er .video_b64 | base64 -d > two-frames.mp4
```

### Audio output

LTX generates stereo audio with the video. Set `audio=false` for a silent MP4.

```sh
multimodal run ltx-2.5:q4_k 'A red kite sways over a grassy field' --set audio=true -o with-audio.mp4
```

```sh
curl -fsS http://127.0.0.1:8000/v1/clips \
  -H 'Content-Type: application/json' \
  -d '{"model":"ltx-2.5:q4_k","prompt":"A red kite sways over a grassy field","audio":true}' \
  | jq -er .video_b64 | base64 -d > with-audio.mp4
```

### Audio guidance

Use ROCm for audio guidance. CUDA audio guidance failed validation. Save a mono or stereo WAV as `beat.wav` with enough audio after the start time to cover the clip. Start the HTTP server with `--device rocm:0` for this example.

```sh
multimodal run ltx-2.5:q4_k 'A red kite sways over a grassy field' --device rocm:0 --set audio_start_time=0.25 --in audio=beat.wav -o audio-guided.mp4
```

```bash
jq -n --rawfile ref1 <(base64 < beat.wav | tr -d '\n') \
  '{"model":"ltx-2.5:q4_k","prompt":"A red kite sways over a grassy field","audio_start_time":0.25,"audio_reference":$ref1}' \
  | curl -fsS http://127.0.0.1:8000/v1/clips \
  -H 'Content-Type: application/json' --data-binary @- \
  | jq -er .video_b64 | base64 -d > audio-guided.mp4
```

### Generation settings

Set size, frame count, frame rate, sampling steps, seed, guidance and a negative prompt. The frame count must be one plus a multiple of eight. Without settings you get 49 frames (2 seconds) at 768x448 with 20 steps on NVIDIA and AMD cards. On CPUs and Apple silicon, which are far slower, you get a short test clip of 9 frames with 6 steps. Fewer steps are faster but look worse.

```sh
multimodal run ltx-2.5:q4_k 'A red kite sways over a grassy field' --size 768x448 --set frames=49 --set fps=24 --steps 20 --seed 42 --set guidance=3 --set negative=blurry -o settings.mp4
```

```sh
curl -fsS http://127.0.0.1:8000/v1/clips \
  -H 'Content-Type: application/json' \
  -d '{"model":"ltx-2.5:q4_k","prompt":"A red kite sways over a grassy field","size":"768x448","num_frames":49,"fps":24,"steps":20,"seed":42,"guidance_scale":3,"negative_prompt":"blurry"}' \
  | jq -er .video_b64 | base64 -d > settings.mp4
```

### Offload

Use automatic offload to fit weights within the available device memory. Start the HTTP server with `multimodal serve --offload auto` for this request.

On a 24 GB card, first unload LTX if a running server has it loaded.

```sh
multimodal stop ltx-2.5-dev:q4_k
```

```sh
multimodal run ltx-2.5:q4_k 'A red kite sways over a grassy field' --size 768x448 --set frames=49 --set fps=24 --steps 20 --seed 42 --set guidance=3 --set negative=blurry --offload auto -o offload.mp4
```

```sh
curl -fsS http://127.0.0.1:8000/v1/clips \
  -H 'Content-Type: application/json' \
  -d '{"model":"ltx-2.5:q4_k","prompt":"A red kite sways over a grassy field","size":"768x448","num_frames":49,"fps":24,"steps":20,"seed":42,"guidance_scale":3,"negative_prompt":"blurry"}' \
  | jq -er .video_b64 | base64 -d > offload.mp4
```

### Weight precision

Select the weights with a model suffix. Pull `ltx-2.5:q8_0` first to request it over HTTP.

```sh
multimodal run ltx-2.5:q8_0 'A red kite sways over a grassy field' -o q8.mp4
```

```sh
curl -fsS http://127.0.0.1:8000/v1/clips \
  -H 'Content-Type: application/json' \
  -d '{"model":"ltx-2.5:q8_0","prompt":"A red kite sways over a grassy field"}' \
  | jq -er .video_b64 | base64 -d > q8.mp4
```

## Precision and memory

Q8_0 is the default on CPU, CUDA, and ROCm, with an estimated 30 GB memory budget. Q4_K used about 17 GB of device memory on ROCm. See `multimodal show ltx-2.5` for the precisions available on your device. See [Build from source](../build.md#development-builds) for development builds.

On Apple silicon with 16 GB of memory, use `ltx-2.5:q4_k` with its default offload settings. It is the only Metal precision and uses about 7.7 GB of peak process memory.

On ROCm, the video build adds switches that you set in the server's environment. `ED_BF16_ACT_ROUND=1` stores activations at BF16 precision, as the PyTorch pipeline does. `ED_ATTN_BF16_GEMM=1` also computes attention in BF16 with F32 accumulation, as PyTorch does, but runs slower than the default attention. On Instinct GPUs, `ED_BF16_GEMM_F32_OUT=1 ED_HIP_BLASLT=1` makes BF16 matrix products faster. Leave both off on Radeon RX 7000 GPUs, where they slow BF16 matrix products down several times.
