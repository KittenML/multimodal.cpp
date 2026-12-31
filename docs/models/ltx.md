# LTX-2.5 video generation

LTX makes a video with sound from a text prompt, a first or last frame, or your own audio. The weights are under the [LTX-2.x Community License](https://huggingface.co/Lightricks/LTX-2.5).

## Run it

Pull the model, then start [`multimodal serve`](../server.md) in another terminal for the HTTP examples.

```sh
multimodal pull ltx-2.5-distilled
multimodal serve
```

The HTTP examples use `jq` to extract MP4s.

### Text to video

Describe a scene and how it moves.

```sh
multimodal run ltx-2.5-distilled 'A red kite sways over a grassy field' -o kite.mp4
```

```sh
curl -fsS http://127.0.0.1:8000/v1/clips \
  -H 'Content-Type: application/json' \
  -d '{"model":"ltx-2.5-distilled","prompt":"A red kite sways over a grassy field"}' \
  | jq -er .video_b64 | base64 -d > kite.mp4
```

Add `"stream":true,"preview":true` for a rough preview while the clip is made, for text to video only.

### Fast version (distilled)

| Model | Choose it for | Runs on |
| --- | --- | --- |
| `ltx-2.5-distilled` | Speed: it always takes 8 + 3 steps | NVIDIA, AMD (ROCm), Linux and Windows CPUs |
| `ltx-2.5` | Control over steps, guidance and the negative prompt | NVIDIA, AMD (ROCm), CPU, Apple silicon (`q4_k`) |

### Image to video

Save a PNG as `day.png` to guide the first frame. Add `night.png` to guide the last one too.

```sh
multimodal run ltx-2.5-distilled 'A red kite sways over a grassy field' --in image=day.png --in end_image=night.png -o guided.mp4
```

```bash
jq -n --rawfile ref1 <(base64 < day.png | tr -d '\n') --rawfile ref2 <(base64 < night.png | tr -d '\n') \
  '{"model":"ltx-2.5-distilled","prompt":"A red kite sways over a grassy field","image":$ref1,"end_image":$ref2}' \
  | curl -fsS http://127.0.0.1:8000/v1/clips \
  -H 'Content-Type: application/json' --data-binary @- \
  | jq -er .video_b64 | base64 -d > guided.mp4
```

### Audio guidance

Save a WAV as `beat.wav`, long enough to cover the clip.

```sh
multimodal run ltx-2.5-distilled 'A red kite sways over a grassy field' --in audio=beat.wav --set audio_start_time=0.25 -o audio-guided.mp4
```

```bash
jq -n --rawfile ref1 <(base64 < beat.wav | tr -d '\n') \
  '{"model":"ltx-2.5-distilled","prompt":"A red kite sways over a grassy field","audio_start_time":0.25,"audio_reference":$ref1}' \
  | curl -fsS http://127.0.0.1:8000/v1/clips \
  -H 'Content-Type: application/json' --data-binary @- \
  | jq -er .video_b64 | base64 -d > audio-guided.mp4
```

### Redo part of a video

On NVIDIA GPUs under Linux. Describe the scene and what happens in a few sentences. This works best when the part runs to the end of the clip.

```sh
multimodal run ltx-2.5-distilled 'A small red sailboat drifts across a calm blue lake in front of green mountains, clear sky, steady camera' \
  --set frames=121 -o boat.mp4
multimodal run ltx-2.5-distilled 'The red sailboat tips over to the left and sinks into the lake, with big splashes of white water, until only empty blue water is left' \
  --in video=boat.mp4 --set retake_start_time=2 --set retake_end_time=5 -o edited.mp4
```

```bash
jq -n --rawfile ref1 <(base64 < boat.mp4 | tr -d '\n') \
  '{"model":"ltx-2.5-distilled","prompt":"The red sailboat tips over to the left and sinks into the lake, with big splashes of white water, until only empty blue water is left","video_reference":$ref1,"retake_start_time":2,"retake_end_time":5}' \
  | curl -fsS http://127.0.0.1:8000/v1/clips \
  -H 'Content-Type: application/json' --data-binary @- \
  | jq -er .video_b64 | base64 -d > edited.mp4
```

The video can be an MP4, MOV, MKV or WebM (H.264, H.265, VP8, VP9 or MPEG-4) of up to 120 seconds and about 18 MiB. The result keeps its length and its size, cropped to multiples of 32. `size` rescales it, and `num_frames` keeps only the start.

## Settings

Set these with `--set name=value`, or under the HTTP name in the request.

| Setting | HTTP name | Values | Default |
| --- | --- | --- | --- |
| `size` | `size` | Multiples of 32, or of 64 for `ltx-2.5-distilled`, up to 4096x2304, 3072x3072 or 2304x4096 | 768x448 |
| `frames` | `num_frames` | One plus a multiple of 8. Up to 625, or 465 at 768x448 and 73 at 1080p (49 on a 24 GB card) | 49 |
| `fps` | `fps` | 1 to 120 | 24 |
| `seed` | `seed` | 0 or more; -1 picks one | 84037 |
| `audio` | `audio` | `false` for a silent clip | true |
| `strength` | `strength` | How closely to keep the first and last frame, 0 to 1 | 0.75 |
| `steps` | `steps` | 1 to 250, only `ltx-2.5` | 20 |
| `guidance` | `guidance_scale` | Up to 100, only `ltx-2.5` | 3 |
| `negative` | `negative_prompt` | What to avoid, only `ltx-2.5` | a short list |
| `retake_audio`, `retake_video` | the same | `false` keeps the old sound or the old picture | true |
| `retake_keep_source` | the same | `false` makes the frames outside the range anew too | true |

On CPUs and Apple silicon, `ltx-2.5` makes 9 frames in 6 steps unless you set more. `ltx-2.5-distilled` refuses `steps`, `guidance` and `negative`.

## Precision and memory

The default is `q8_0`, or `q4_k` on Apple silicon. Choose another with a suffix, such as `ltx-2.5:q4_k`, and pull it before you use it over HTTP. See `multimodal show ltx-2.5` for all of them.

| Memory for full speed, 49 frames at 768x448 | `q8_0` | `bf16` |
| --- | --- | --- |
| `ltx-2.5`, NVIDIA | 21 GB | 38 GB |
| `ltx-2.5-distilled`, NVIDIA | 23 GB | 39 GB |
| `ltx-2.5-distilled`, CPU | 29 GB | 52 GB |

- With less memory it still runs, but slower. If a model does not fit, add `--offload 8GB` to `run` or `serve`.
- On a 12 or 16 GB card, or a 16 GB Mac, use `ltx-2.5:q4_k`. A 12 GB card makes up to 121 frames at 768x448, or 49 at 1280x704.
- A CPU with 16 GB of memory takes many minutes per clip.
- For `bf16` on a 24 GB NVIDIA card under Linux, `--offload 20GB` is faster. Leave it out if clips then take minutes.
- Under Linux, a card with about 45 GB free (`q8_0`) or 75 GB (`bf16`) keeps the model loaded and holds 34 or 61 GiB. `multimodal stop ltx-2.5-distilled` frees it, as do five idle minutes.
- On Windows and WSL2, close other programs that use the GPU, or clips can get much slower.

Set these in the server's environment if you need them:

| Variable | What it does |
| --- | --- |
| `ED_LTX_KEEP_LOADED=0` | Frees the memory of a large NVIDIA card after each clip |
| `ED_LTX_FUSED_DIT=0` | A seed gives the same clip whatever memory is free, but slower |
| `ED_BF16_GEMM_F32_OUT=1 ED_HIP_BLASLT=1` | Faster `bf16` on AMD Instinct cards. Do not set them on Radeon cards |

Some seeds draw odd shapes at 9 frames. With prompts over about 70 words, the sound of `ltx-2.5-distilled` is a little quieter.

Benchmarks: [LTX-2.5](../benchmarks/ltx-2-5.md), [fast version](../benchmarks/ltx-2-5-distilled.md).
