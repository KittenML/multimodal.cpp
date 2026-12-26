# Real-ESRGAN

Upscales pictures and videos with [Real-ESRGAN](https://github.com/xinntao/Real-ESRGAN) (BSD-3-Clause). The release packages include it for x86-64 Linux, on CPUs and NVIDIA GPUs.

## Run it

```sh
multimodal pull real-esrgan
multimodal run real-esrgan photo.jpg                 # writes photo_out.jpg
multimodal run real-esrgan photo.png -o large.png
multimodal run real-esrgan pictures/ -o results/     # every picture in a folder
multimodal run real-esr-animevideov3 clip.mp4        # writes clip_out.mp4
```

To upscale the picture an image model makes, name the upscaler in its run. `outscale`, `tile` and `repeats` then apply to
the upscaler:

```sh
multimodal run z-image 'A red fox in fresh snow' --set upscaler=real-esrgan -o fox.png
```

```sh
multimodal serve
curl -fsS http://127.0.0.1:8000/v1/images/upscale \
  -H 'Content-Type: application/json' \
  -d "{\"model\":\"real-esrgan\",\"image\":\"$(base64 -w0 photo.jpg)\"}" \
  | jq -er .image_b64 | base64 -d > large.png
```

Videos go to `/v1/videos/upscale`, with the file in `video`, and come back as `video_b64`.

## Models

| Model | Scale | For |
|---|---|---|
| `real-esrgan-x4plus` (`real-esrgan`) | 4 | photos |
| `real-esrnet-x4plus` | 4 | photos, smoother (no GAN) |
| `real-esrgan-x2plus` | 2 | photos |
| `real-esrgan-x4plus-anime` | 4 | drawings |
| `real-esr-animevideov3` | 4 | animation video, small and fast |
| `real-esr-general-x4v3` | 4 | general scenes, small and fast, with adjustable noise removal |

Every model comes as `f16` (the default) and `f32`: `multimodal run real-esrgan:f32 photo.jpg`.

## Settings

Give a setting with `--set name=value`, or as a field of the request.

| Setting | Default | Meaning |
|---|---|---|
| `outscale` | the model's scale, once per repeat | size of the result relative to the input, for example 3.5 |
| `tile` | 0 (off) | upscale in tiles of this side, for large pictures on a small GPU |
| `tile_pad` | 10 | overlap around each tile |
| `pre_pad` | 0 | reflected border added before upscaling |
| `repeats` | 1 | run the model this many times, up to 4; each run multiplies the size |
| `alpha_upsampler` | `realesrgan` | how transparency is upscaled: `realesrgan` or `bicubic` |
| `denoise_strength` | 0.5 | `real-esr-general-x4v3` only: 0 keeps noise, 1 removes it |
| `fps` | 0 | videos: output frame rate; 0 keeps the input's |

## Files

Pictures: PNG, JPEG, WebP, BMP and TIFF. 16-bit and grey pictures stay 16-bit and grey, and transparency is kept in PNG, WebP and TIFF. The result has the input's format; `-o` with another ending picks a different one.

Videos: MP4, MOV, MKV, WebM, AVI, FLV, GIF and MPEG-TS. The result is MP4 with H.264 video and the input's sound. Video, WebP, BMP and TIFF need FFmpeg, which the release packages include.
