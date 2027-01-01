# Real-ESRGAN upscaling

Real-ESRGAN upscales pictures and videos.

It is [xinntao/Real-ESRGAN](https://github.com/xinntao/Real-ESRGAN) (BSD-3-Clause).

## Models

| Model | Precisions | Scale | For |
| --- | --- | --- | --- |
| `real-esrgan-x4plus` (`real-esrgan`) | `f16`, `f32` | 4 | photos |
| `real-esrnet-x4plus` | `f16`, `f32` | 4 | photos, smoother (no GAN) |
| `real-esrgan-x2plus` | `f16`, `f32` | 2 | photos |
| `real-esrgan-x4plus-anime` | `f16`, `f32` | 4 | drawings |
| `real-esr-animevideov3` | `f16`, `f32` | 4 | animation video, small and fast |
| `real-esr-general-x4v3` | `f16`, `f32` | 4 | general scenes, small and fast, with adjustable noise removal |

`f16` is the default. Name `f32` with `multimodal run real-esrgan:f32 photo.jpg`.

| Feature | Verified or checked on |
| --- | --- |
| Pictures | NVIDIA and AMD GPUs on x86-64 Linux, an NVIDIA GPU on Windows, x86-64 Linux and Windows CPUs, ARM64 Linux CPUs, an Apple M6 Mac, an iPhone 17 Pro (GPU), a Galaxy S25 (CPU) |
| Videos | x86-64 Linux and Windows CPUs, a Galaxy S25 (CPU) |

The release packages include it for x86-64 Linux (CPU, NVIDIA or AMD), ARM64 Linux, Windows (CPU or NVIDIA), Apple silicon macOS, Android (CPU) and the [iPhone app](../hardware/iphone.md).

## Run it

On [the local page](../ui.md), press **Upscale** under a result on **Images** or **Video**, or use **Upscale a file** to add your own. Then press **Upscale**. Or in a terminal:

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

On an NVIDIA GPU the server upscales the next waiting picture while it encodes the one before, so main memory can hold
one more finished picture: the result's width × height × 3 bytes, a third more with transparency and twice that for 16-bit
pictures. That is 11 MB for a 640×360 picture at 4x and 100 MB for 1920×1080; the largest result, a gigapixel, takes
3 GB. A video runs on its own.

## Settings

Give a setting with `--set name=value`, or as a field of the request.

| Setting | Default | Meaning |
|---|---|---|
| `outscale` | the model's scale, once per repeat | size of the result relative to the input, for example 3.5 |
| `tile` | 0 (off) | upscale in tiles of this side, for large pictures on a small GPU. On a CPU, 0 uses tiles of 512 for a picture of more than 1,048,576 pixels (four times that for `real-esrgan-x2plus`, with tiles of 1024) |
| `tile_pad` | 10 | overlap around each tile |
| `pre_pad` | 0 | reflected border added before upscaling |
| `repeats` | 1 | run the model this many times, up to 4; each run multiplies the size |
| `alpha_upsampler` | `realesrgan` | how transparency is upscaled: `realesrgan` or `bicubic` |
| `denoise_strength` | 0.5 | `real-esr-general-x4v3` only: 0 keeps noise, 1 removes it |
| `fps` | 0 | videos: output frame rate; 0 keeps the input's |

## Files

Pictures: PNG, JPEG, WebP, BMP and TIFF. The result has the input's format; `-o` with another ending picks a different one. The release packages cannot write WebP (their FFmpeg has no WebP encoder), so give a WebP picture another ending: `-o photo_out.png`. 16-bit pictures stay 16-bit and transparency is kept in PNG and TIFF. Grey pictures stay grey in PNG; a JPEG of one has three channels.

Videos: MP4, MOV, MKV, WebM, AVI, FLV, GIF and MPEG-TS. The result is MP4 with H.264 video and the input's sound. Video, WebP, BMP and TIFF need FFmpeg, which the release packages include.
