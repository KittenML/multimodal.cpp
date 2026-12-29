# LTX-2.5 video generation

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

Both versions support previews for text to video without references. Select **Show rough preview frame while generating** on the local Video page. In the HTTP example above, add `"stream":true,"preview":true` and read the events instead of piping them to `jq`. Each step includes a small PNG from near the middle of the clip in `preview_b64`.

### Image to video

Save a PNG or JPEG, here `day.png`, to guide the first frame.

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

`strength` sets how closely the clip keeps its first and last frame, from 0 (almost no influence) to 1 (it holds them fixed). The default is 0.75. Use `--set strength=0.9` or the JSON field `"strength":0.9`.

### Last-frame guidance

Save a second one, here `night.png`, to guide the last frame. Pair it with `day.png` to guide both ends of the clip.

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

For `ltx-2.5`, use ROCm for audio guidance: its CUDA audio guidance failed validation. `ltx-2.5-distilled` takes audio too ([below](#fast-version-distilled)). Save a mono or stereo WAV as `beat.wav` with enough audio after the start time to cover the clip. Start the HTTP server with `--device rocm:0` for this example.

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

### Redo part of a video

Make a time range of a video again from a prompt, picture and sound, and keep the rest. This needs an NVIDIA card on Linux. Describe the whole clip as it should look after the change.

```sh
multimodal run ltx-2.5-distilled 'A red kite sways over a grassy field, then dives toward the grass' --in video=kite.mp4 --set retake_start_time=1.0 --set retake_end_time=2.0 -o edited.mp4
```

```bash
jq -n --rawfile ref1 <(base64 < kite.mp4 | tr -d '\n') \
  '{"model":"ltx-2.5-distilled","prompt":"A red kite sways over a grassy field, then dives toward the grass","video_reference":$ref1,"retake_start_time":1.0,"retake_end_time":2.0}' \
  | curl -fsS http://127.0.0.1:8000/v1/clips \
  -H 'Content-Type: application/json' --data-binary @- \
  | jq -er .video_b64 | base64 -d > edited.mp4
```

- The video is MP4, MOV, MKV or WebM with H.264, H.265, VP8, VP9 or MPEG-4, up to 25 MiB. A request to `multimodal serve` holds about 18 MiB of video.
- A clip is at most 625 frames and 120 seconds, within the model's pixel limit: 465 frames at 768x448, 73 at 1080p (49 on a 24 GB card). For a video over that, keep only its start with `num_frames`, or give a smaller `size`.
- The result has the source's size, cropped to multiples of 32, and its length. The frame rate is rounded to a whole number (29.97 plays at 30, with the sound cut to match), a variable frame rate is played at its average, and non-square pixels are stretched to square ones. With `size` the video is first scaled and cropped to that size. With `num_frames` (`frames` on the command line) only that many frames from the start are kept and edited.
- The model works in steps of 8 frames, so the redone range is rounded out to them. The reply's `effective.retake.frames` gives the frames that were redone. Frames and sound outside it are copied from the source and encoded again. `retake_keep_source=false` returns the whole clip as the model reconstructs it, as the publisher's pipeline does.
- `retake_audio=false` keeps the source's sound and `retake_video=false` keeps its picture.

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

### Fast version (distilled)

`ltx-2.5-distilled` is the publisher's own fast version of the model. It runs on NVIDIA cards, on AMD Radeon cards with ROCm, on x86-64 and ARM64 Linux CPUs and on x86-64 Windows CPUs, makes clips with sound from text, a first frame, a last frame or both, or your own audio, and needs fewer steps than `ltx-2.5`. On 200 prompts, run with the publisher's own pipeline, automatic checks showed no clear loss against `ltx-2.5` at 20 steps: clips from a start image are slightly less sharp, and text-to-video clips move more and flicker more.

```sh
multimodal run ltx-2.5-distilled 'Ocean waves crash against dark rocks, spraying white foam' -o fast.mp4
```

```sh
curl -fsS http://127.0.0.1:8000/v1/clips \
  -H 'Content-Type: application/json' \
  -d '{"model":"ltx-2.5-distilled","prompt":"Ocean waves crash against dark rocks, spraying white foam"}' \
  | jq -er .video_b64 | base64 -d > fast.mp4
```

It follows the publisher's recipe: 8 steps at half the size, an upscaler, then 3 steps at the full size. The steps are fixed and there is no guidance, so `steps`, `guidance` and `negative` do not apply. Width and height must be multiples of 64.

Guide the first and last frame as with `ltx-2.5`, with `day.png` and `night.png` from above:

```sh
multimodal run ltx-2.5-distilled 'A red kite sways over a grassy field' --in image=day.png --in end_image=night.png -o fast-two-frames.mp4
```

```bash
jq -n --rawfile ref1 <(base64 < day.png | tr -d '\n') --rawfile ref2 <(base64 < night.png | tr -d '\n') \
  '{"model":"ltx-2.5-distilled","prompt":"A red kite sways over a grassy field","image":$ref1,"end_image":$ref2}' \
  | curl -fsS http://127.0.0.1:8000/v1/clips \
  -H 'Content-Type: application/json' --data-binary @- \
  | jq -er .video_b64 | base64 -d > fast-two-frames.mp4
```

Guide it with your own audio, which also becomes the sound of the clip. Save a mono or stereo WAV as `beat.wav` with enough audio after the start time to cover the clip. A first frame, a last frame or both can be added. This has been tried under Linux on a 48 GB NVIDIA card, a Radeon RX 7900 XTX and x86-64 and ARM64 server CPUs, and on Windows on a 24 GB NVIDIA L4 and a server CPU.

```sh
multimodal run ltx-2.5-distilled 'A red kite sways over a grassy field' --in audio=beat.wav --set audio_start_time=0.25 -o fast-audio.mp4
```

```bash
jq -n --rawfile ref1 <(base64 < beat.wav | tr -d '\n') \
  '{"model":"ltx-2.5-distilled","prompt":"A red kite sways over a grassy field","audio_start_time":0.25,"audio_reference":$ref1}' \
  | curl -fsS http://127.0.0.1:8000/v1/clips \
  -H 'Content-Type: application/json' --data-binary @- \
  | jq -er .video_b64 | base64 -d > fast-audio.mp4
```

On NVIDIA cards `q8_0` needs about 23 GB of free graphics memory and `bf16` about 39 GB. With less, the model streams its weights and a clip takes several times longer. On Windows with a 24 GB NVIDIA L4 and 32 GB of main memory, `multimodal run` needs about 4 minutes for a clip of 121 frames with `q8_0` and 29 minutes with `bf16`, loading included. The files are larger than the memory, so they are read from the disk again: once for each run with `q8_0`, and in every step with `bf16`. On a running server the next clip of 49 frames takes 19 seconds with `q8_0`. On a Radeon RX 7900 XTX a clip of 49 frames at 768x448 takes about 1 minute with `q8_0` and 4.5 minutes with `bf16`, which does not fit on the card. On a CPU the same clip takes about 6 minutes on a server processor. For full speed it needs about 29 GB of free memory with `q8_0` and 52 GB with `bf16`. On Windows with 8 cores of a server processor (Xeon, Sapphire Rapids) it takes 11 minutes with `q8_0` and 13 to 15 with `bf16`. A Windows PC with 16 GB of memory can run it too, because the weights are read from the model file: with 4 of these cores the clip takes 32 minutes with `q8_0`. On ARM64 Linux with 8 Arm Neoverse V3 cores it takes 40 minutes with `q8_0` and 47 with `bf16`. At 9 frames some seeds draw odd shapes, as the publisher's pipeline does. With prompts longer than about 70 words the sound is about 2 dB quieter than the publisher's.

The files of the two versions look the same from outside. The server therefore checks the weights when it loads them and refuses a distilled file under `ltx-2.5-dev`, or the reverse. Weights that match neither, such as a fine-tune, load with a warning in the log.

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

On a CPU, the Q8_0 default also runs on a Windows PC with 16 GB of memory, because it reads its weights from the model file. The default CPU clip takes 23 minutes there with 4 cores (Xeon, Sapphire Rapids), and 7 minutes on a Windows server with 8 of these cores and 64 GB. On that server Q4_K takes 12 minutes, with 20 instead of 24 GiB of memory in use and 11 instead of 7 GiB committed.

On CUDA, `ltx-2.5:bf16` keeps its whole denoiser on the card with about 38 GB of free device memory, for example on a card with 48 GB. On a smaller card part of the weights streams during every step. A clip of 49 frames at 768x448 with a new prompt then takes 24 s on an RTX 5090 with a Core Ultra 9 285K, and 81 to 84 s on an RTX 4090 with an i9-12900K (53 s with `--offload 20GB`, see below). Q8_0 is still faster on the RTX 4090. On a smaller RTX 30 card a `bf16` clip is much slower than Q8_0 (on a 24 GB RTX 3090 under Linux about 80 s, or 48 s with `--offload 6GB`, against 33 s), and on Windows and under WSL2 it takes minutes, so keep Q8_0 there.

On NVIDIA cards with compute capability 8.9, 9.0 or 12.0 (for example RTX 40, RTX 50, L40S, H100 and RTX PRO 6000), and, on Linux and WSL2, on an A100, an A40 and 24 GB RTX 30 and RTX A5000 cards such as the RTX 3090, `ltx-2.5:q8_0` and `ltx-2.5:bf16` run the denoiser on our own CUDA kernels. A10, A30 and smaller RTX 30-class cards run edge-dit.cpp's denoiser for these precisions. `q8_0` needs the whole denoiser and the clip to fit in free memory, about 21 GB at 768x448 and 49 frames. On an RTX 4090 under Linux, in a PCIe 4 x16 slot, with 8 or more processors and 16 GiB of main memory free (a container's limits count), it then keeps only 28 of the denoiser's 48 blocks on the card and reads the other 20 from the model file in every step, while the card computes. The frames are the same, and at 768x448 and 49 frames the peak drops from 20.5 to 14.1 GiB, the text encoder's. With a Core i5-13400 that clip takes about 0.2 s (1 %) longer than with every block on the card, and one of 121 frames as long. This starts at 4,096 video tokens counted over both guidance passes, which 768x448 and 49 frames of `ltx-2.5` passes. At 768x448, the first stage of `ltx-2.5-distilled` is smaller than that and keeps every block. Its second stage keeps them too while the weights the first one loaded can stay on the card. With ECC on (about 22.5 GiB of card memory) they cannot, and a clip of 121 frames reads blocks again in its second stage, with the same frames and no slower. Editing a video with it runs one pass, so blocks are read again from 97 frames at 768x448; at 121 frames the peak drops from 22.9 to 18.6 GiB. The server log says when blocks are read again, and `ED_LTX_STREAM_Q8=0` turns it off. `bf16` does not (see below). Other `q8_0` and `bf16` requests run on edge-dit.cpp's denoiser, and the server log names the reason:

- Requests with input audio.
- Servers started with `--offload`, when edge-dit.cpp's denoiser fits in that budget. It then stays loaded between clips, for example `q8_0` with `--offload auto` on 32 GB. For our denoiser, leave `--offload` out, except with `bf16` on a card under 30 GiB (see below).
- `bf16` on a card under 30 GiB without `--offload SIZE` (see below).
- With `q8_0`, very large clips, from an estimated 20,000 video tokens (width/32 x height/32 x latent frames). They need more than the 23.3 GiB that `q8_0` may use by default, unless the card can hold every part (see below).

Under native Linux, `ltx-2.5:q4_k` runs on our own kernels too, on compute capability 8.6, 8.9 and 12.0 (for example RTX 3060, RTX 4090 and RTX 5090). It does not need room for the whole denoiser. If not every block fits, the server keeps the denoiser's weights and buffers within 4 GB and reads the other blocks from the model file in every step, while the card computes. Larger clips read every block in every step and need more than 4 GB for their buffers. On an RTX 3060 12 GB, a clip of 49 frames at 768x448 takes about 87 s instead of 163 s. The peak of the whole clip, about 5 GB, comes from the text encoder or the video decode, not from the denoiser. `--offload 3GB` gives the denoiser less than 4 GB.

If not every block of `bf16` fits, our denoiser can keep as many blocks as its share of the card allows and read the others from the model file in every step, while the card computes. The clip is the same, byte for byte, as with every block on the card. On cards with 30 GiB or more, for example an RTX 5090, this is the default. On a smaller card set `--offload SIZE`, below the card's memory (`--offload auto` does not turn it on). It is not the default there because one image-to-video run on an RTX 4090 took more than twice as long as on edge-dit.cpp's denoiser: if your clips take minutes with it, leave `--offload` out.

- By default, on a card with 30 GiB or more, the share is 5 GiB. A clip that loads the text encoder onto the card in one piece, as a new prompt does on an RTX 5090 with nothing else running, needs that memory anyway, and the denoiser uses as much, about 24 GB. A repeated prompt does not load the text encoder and gets 5 GiB. On that RTX 5090 it then takes 35 s instead of 24 s with `ltx-2.5:bf16`, and 20 s instead of 14 s with `ltx-2.5-distilled:bf16`.
- `--offload SIZE` gives LTX that much of the card instead. More makes `bf16` faster, because every block on the card is one less to read in every step. On A100, A40 and RTX 30 cards it takes no more than the default share, whatever the SIZE. Use a SIZE below the card's memory.

  `ltx-2.5:bf16`, 768x448, 49 frames. Peak card memory, then seconds per clip with a new and with a repeated prompt:

  | | RTX 4090, i9-12900K | RTX 5090, Core Ultra 9 285K |
  |---|---|---|
  | default | 6.4 GB; 81 to 84 s, 75 s (edge-dit.cpp's denoiser) | 25.5 GB; 24 s, 35 s |
  | `--offload 12GB` | 10.7 GB; 65 s, 58 s | 10.9 GB; 31 s, 29 s |
  | `--offload 16GB` | 15.7 GB; 60 s, 52 s | 15.9 GB; 28 s, 26 s |
  | `--offload 20GB` | 18.8 GB; 53 s, 47 s | 19.0 GB; 25 s, 24 s |

- The blocks come from the operating system's file cache. If they do not fit there, they come from the disk in every step, and a clip takes minutes: then use `q8_0`. In tests, 21 GB of available system memory (`free -h`) was enough on an RTX 5090 by default, and 30 GB on an RTX 4090 with `--offload 20GB`.

On cards with 12 or 16 GB, run `ltx-2.5:q4_k` without `--offload`. With as little free memory, the `q8_0` default streams its weights and is slower. This was measured on a 24 GB NVIDIA L4 on Windows, with a slow disk and the rest of the card's memory taken by another program: the first clip of 49 frames at 768x448 took 303 s with 15 GiB free and 310 s with 11 GiB, against 159 s and 169 s with `q4_k`. `--offload auto` works too, but can be slower: with 15 GB free on an RTX 5090, a clip took 17 s with it and 14 s without.

The largest clips that worked on the RTX 3060 12 GB were 121 frames at 768x448 and 49 frames at 1280x704. With 73 frames at 1280x704 the request fails at the end, when the video is decoded, because the decoder needs more memory than the card has.

The two denoisers round differently, so the same request and seed can give a slightly different clip on the other one. When another program holds memory, or when a clip is close to the limit, the choice can change from one request to the next. Set `ED_LTX_FUSED_DIT=0` in the server's environment to always use edge-dit.cpp's denoiser.

On Radeon RX 7000 and RX 9000 cards, `ltx-2.5:q8_0` and `ltx-2.5:q4_k` run on our own kernels too, also under WSL2. They do not need room for the whole denoiser: the server keeps as many blocks as fit on the card and reads the others from the model file in every step. Requests with a last-frame image or with input audio run on edge-dit.cpp's denoiser here, as do the `--offload` requests in the list above, `bf16` and all other AMD cards. If you set `--offload SIZE` and our denoiser runs, it stays within that size. To turn our denoiser off, set `ED_LTX_FUSED_DIT=0`. That is supported, but not the optimal path: on an RX 7900 XTX with `q8_0`, a clip of 49 frames at 768x448 then takes 74 s instead of 50 s.

On NVIDIA cards on Windows and under WSL2, `multimodal serve` and `multimodal run` use our denoiser with `q8_0`. If a clip does not fit beside a program that keeps the card busy, it is made on edge-dit.cpp's denoiser. If such a program starts during a clip, a step can get stuck: then the runner is restarted, the clip is made again on edge-dit.cpp's denoiser with the same seed, and a warning says so. That is supported, but not the optimal path: on an RTX 4090 under WSL2 with `q8_0`, such a clip of 49 frames at 768x448 took 79 s instead of about 46 s. Native Windows follows the same rules, but a stuck step has only been tried under WSL2. A `multimodal-server` that you start yourself is not restarted by anything, so there our denoiser is off by default. It is also off with `q4_k` and `bf16`, which were not tested there beside other programs. `ED_LTX_FUSED_DIT=1` turns it on, but in a server that you start yourself a stuck step then lasts as long as the other program runs. Our denoiser needs NVML there, NVIDIA's management library, which comes with the driver; a container without the driver's `utility` part does not have it.

Under native Linux, on a card that can hold the whole model and a clip, `bf16` and `q8_0` keep everything loaded between clips: our denoiser, the text encoder and the video and audio decoders. `bf16` does so with about 75 GiB of free memory when the model loads, for example on an 80 GB card that nothing else uses, and `q8_0` with about 45 GiB, for example on a 48 GB RTX 6000 Ada (an L40S has slightly too little). Clips are then faster, but the waiting server holds memory that other programs cannot use: about 61 GiB with `bf16` and 34 GiB with `q8_0`. Without this a waiting `q8_0` server holds about 1 GiB. On an RTX 6000 Ada a `q8_0` clip of 49 frames at 768x448 takes 19 s with everything loaded and 22 s without.

The memory comes back in these cases:

- `multimodal serve` unloads the model five minutes after its last request (`--keep-alive`), and `multimodal stop ltx-2.5-dev:q8_0` does it at once.
- With the default `--max-memory`, `bf16` and `q8_0` run alone. When you ask for another model, the server unloads LTX first.
- With a higher `--max-memory`, where another model may stay loaded beside LTX, the server does not keep everything loaded. The text encoder and the decoders are then loaded for every clip.
- When a clip does not fit beside another program, LTX gives up the text encoder and the decoders and loads them for every clip from then on. Only if `bf16` still does not fit does it read part of its weights in every step. A waiting server gives nothing back by itself.

To switch it off, start the server with `ED_LTX_KEEP_LOADED=0`. With `ED_LTX_KEEP_LOADED=1` it also applies under a higher `--max-memory`. Switched off, `bf16` still keeps the denoiser's weights, about 36 GiB, when about 63 GiB are free. On a card with 80 GB `bf16` is more than twice as fast as `q8_0`.

To hold even less, set `ED_LTX_FUSED_DIT=0`; clips then take longer. If you run `multimodal-server` with your own config file, a lower `max_vram_gb` works too, at the cost of loading the weights for every clip.

On Apple silicon with 16 GB of memory, use `ltx-2.5:q4_k` with its default offload settings. It is the only Metal precision and uses about 7.7 GB of peak process memory.

On ROCm, the video build adds switches that you set in the server's environment. `ED_BF16_ACT_ROUND=1` stores activations at BF16 precision, as the PyTorch pipeline does. `ED_ATTN_BF16_GEMM=1` also computes attention in BF16 with F32 accumulation, as PyTorch does, but runs slower than the default attention. On Instinct GPUs, `ED_BF16_GEMM_F32_OUT=1 ED_HIP_BLASLT=1` makes BF16 matrix products faster. Leave both off on Radeon RX 7000 GPUs, where they slow BF16 matrix products down several times.
