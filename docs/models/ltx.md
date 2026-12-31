# LTX-2.5 video generation

LTX-2.5 makes a video with sound from a text prompt.

You can also give it a first frame, a last frame or your own audio. The [publisher checkpoint](https://huggingface.co/Lightricks/LTX-2.5) needs Hugging Face approval.

## Models

| Model | Choose it for | Runs on |
|---|---|---|
| `ltx-2.5-distilled` | speed: far fewer steps | NVIDIA, AMD (ROCm), Linux and Windows CPUs |
| `ltx-2.5` | control over steps and guidance | NVIDIA, AMD (ROCm), CPU, Apple silicon (`q4_k`) |

## Run it

CLI:

```sh
multimodal pull ltx-2.5-distilled
multimodal run ltx-2.5-distilled 'A red kite sways over a grassy field' -o kite.mp4
```

HTTP, with [`multimodal serve`](../server.md) running in another terminal (the examples use `jq`):

```sh
curl -fsS http://127.0.0.1:8000/v1/clips \
  -H 'Content-Type: application/json' \
  -d '{"model":"ltx-2.5-distilled","prompt":"A red kite sways over a grassy field"}' \
  | jq -er .video_b64 | base64 -d > kite.mp4
```

## Fast version (distilled)

`ltx-2.5-distilled` always runs 8 + 3 steps.

- `steps`, `guidance` and `negative` do not apply.
- Width and height must be multiples of 64.
- Compared with `ltx-2.5` at 20 steps, clips from a start image are slightly less sharp, and text-to-video clips move and flicker more.

## Pictures and audio

| Input | Command line | HTTP field |
|---|---|---|
| First frame | `--in image=day.png` | `image` |
| Last frame | `--in end_image=night.png` | `end_image` |
| How closely to keep them, 0 to 1 (default 0.75) | `--set strength=0.9` | `strength` |
| Your own audio (WAV) and where to start in it, in seconds | `--in audio=beat.wav --set audio_start_time=0.25` | `audio_reference`, `audio_start_time` |
| No sound | `--set audio=false` | `audio` |

Over HTTP, send files as base64:

```bash
jq -n --rawfile ref1 <(base64 < day.png | tr -d '\n') \
  '{"model":"ltx-2.5-distilled","prompt":"A red kite sways over a grassy field","image":$ref1}' \
  | curl -fsS http://127.0.0.1:8000/v1/clips -H 'Content-Type: application/json' --data-binary @- \
  | jq -er .video_b64 | base64 -d > guided.mp4
```

## Settings

| Setting | Command line | HTTP field |
|---|---|---|
| Size | `--size 768x448` | `size` |
| Frames (one plus a multiple of 8) | `--set frames=49` | `num_frames` |
| Frame rate | `--set fps=24` | `fps` |
| Seed | `--seed 42` | `seed` |
| Steps (`ltx-2.5` only) | `--steps 20` | `steps` |
| Guidance (`ltx-2.5` only) | `--set guidance=3` | `guidance_scale` |
| Negative prompt (`ltx-2.5` only) | `--set negative=blurry` | `negative_prompt` |

Defaults:

| Where | Frames | Size | Steps (`ltx-2.5`) |
|---|---|---|---|
| Unless listed below | 49 (2 seconds) | 768x448 | 20 |
| `ltx-2.5` on CPUs and Apple silicon (a short test clip) | 9 | | 6 |

Limits:

| Size | Most frames |
|---|---|
| Any | 625 |
| 768x448 | 465 |
| 1080p | 73 (49 on a 24 GB card) |

- A clip is shorter at larger sizes.
- The largest pictures are 4096x2304, 3072x3072 and 2304x4096.

For a rough preview of a text-to-video clip while it is made, select **Show rough preview frame while generating** on the Video page, or send `"stream":true,"preview":true` and read the events.

## Redo part of a video

NVIDIA on Linux only. Describe the scene and what happens in a few sentences. This works best when the range runs to the end of the clip.

```sh
multimodal run ltx-2.5-distilled 'A small red sailboat drifts across a calm blue lake in front of green mountains, clear sky, steady camera' \
  --set frames=121 -o boat.mp4
multimodal run ltx-2.5-distilled 'A red sailboat drifts on a calm lake in front of green mountains. Suddenly a dense wall of thick white fog pours across the water from the left. It swallows the mountains, the shore and the sky, until the whole picture is white and the sailboat has disappeared in the fog.' \
  --in video=boat.mp4 --set retake_start_time=2 --set retake_end_time=5 -o edited.mp4
```

- HTTP fields: `video_reference` (base64), `retake_start_time`, `retake_end_time`.
- Input: MP4, MOV, MKV or WebM with H.264, H.265, VP8, VP9 or MPEG-4 video, up to 25 MiB and 120 seconds (about 18 MiB through `multimodal serve`).
- The result keeps the size (cropped to multiples of 32) and length of your video. `size` rescales it, and `num_frames` keeps only the start.
- `retake_audio=false` keeps the old sound and `retake_video=false` keeps the old picture.
- Frames outside the range are copied from your video. `retake_keep_source=false` returns the model's version of the whole clip instead.

## Precision and memory

- The default is `q8_0` (`q4_k` on Apple silicon).
- Pick another with a suffix, such as `ltx-2.5:q4_k`, and pull it first to use it over HTTP.
- `multimodal show ltx-2.5` lists what your device offers.

Free memory for full speed, at 768x448 and 49 frames:

| | `q8_0` | `bf16` |
|---|---|---|
| `ltx-2.5`, NVIDIA card | 21 GB | 38 GB |
| `ltx-2.5-distilled`, NVIDIA card | 23 GB | 39 GB |
| `ltx-2.5-distilled`, CPU | 29 GB | 52 GB |

With less, it still runs but reads weights from disk and is slower.

| Your machine | What to do |
|---|---|
| 12 or 16 GB card | Use `ltx-2.5:q4_k`. A 12 GB RTX 3060 made up to 121 frames at 768x448, or 49 at 1280x704 |
| Apple silicon with 16 GB | Use `ltx-2.5:q4_k` (about 7.7 GB at peak) |
| PC with 16 GB of RAM, on the CPU | It works, but takes many minutes per clip |
| 24 GB NVIDIA card under Linux, `bf16` | `--offload 20GB` is faster (53 s instead of 81 s on an RTX 4090). If clips then take minutes, leave it out |

To use less graphics memory, add a size such as `--offload 8GB` to `multimodal run` or `multimodal serve`. It is slower.

Timings: [benchmarks](../benchmarks/ltx-2-5.md), [fast version](../benchmarks/ltx-2-5-distilled.md).

## LTX notes

### Keeping the model loaded

- `multimodal serve` unloads the model after five idle minutes (`--keep-alive`).
- `multimodal stop ltx-2.5-distilled` does it at once.
- Under Linux, a card with about 45 GiB free (`q8_0`) or 75 GiB (`bf16`) keeps everything loaded between clips and holds 34 or 61 GiB.
- Set `ED_LTX_KEEP_LOADED=0` in the server's environment to prevent that.

### Known gaps and switches

- At 9 frames, some seeds draw odd shapes, as the publisher's pipeline does.
- With prompts over about 70 words, the sound of `ltx-2.5-distilled` is about 2 dB quieter than the publisher's.
- On Windows and WSL2, close programs that keep the GPU busy. Otherwise a clip can switch to a slower path: supported, but not optimal (79 s instead of 46 s on an RTX 4090).
- `ED_LTX_FUSED_DIT=0` turns off our faster GPU code, so a seed gives the same clip whatever memory is free. Supported, but not optimal (74 s instead of 50 s on an RX 7900 XTX).
- On AMD Instinct cards, `ED_BF16_GEMM_F32_OUT=1 ED_HIP_BLASLT=1` makes `bf16` faster. Do not set them on Radeon cards.
