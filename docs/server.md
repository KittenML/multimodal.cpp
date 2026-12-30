# HTTP API

After [installing Multimodal.cpp](install.md), pull a model and start the server. To connect an app such as Open WebUI, see [Use it from other apps](apps.md).

```sh
multimodal pull kokoro
multimodal serve
```

This run uses a cached Kokoro model.

```text
kokoro:f32 already up to date
serving  127.0.0.1:8000   idle 5m   runner memory 24 GB
open     http://127.0.0.1:8000
```

Open that address in a browser to use the [local page](ui.md): download and delete models, make speech, pictures and videos, and turn recordings, videos or your microphone into text. The page works offline, shows the command and API request behind each result, and keeps the last 500 results in that browser, and favourites until you delete them. A text becomes one recording with several voices when two or more lines start with the name of a voice, like `Bella: Hello.` Where the model can, speech plays while it is made and a transcript shows its words as they come; you can turn either off on the page. It is served only on a loopback address. Turn it off with `--no-ui`.

The server listens on `127.0.0.1:8000` by default. Change the address with `--host` and `--port`. Use `--models kokoro,whisper-large-v3-turbo` to select the models to serve. Use `--device`, `--offload` and `--threads` to configure inference. For authenticated remote access, use a reverse proxy.

On a loopback bind, send a loopback `Host` header or the bind address. If a request includes `Origin`, it must be a loopback HTTP or HTTPS origin, or one named with `--allow-origin`. A web page served from such an origin, such as a local app on `http://localhost:3000`, can call the API from the browser. To let a browser extension or a web app on another address use the models, name its origin exactly, once for each: `multimodal serve --allow-origin chrome-extension://EXTENSION_ID`. Whatever that page runs uses your computer, so name only ones you trust. It cannot download, delete, unload or manage anything, or see or use your saved voices. An app in a Docker Desktop container can call the server as `host.docker.internal`, with the same limits. JSON routes require `Content-Type: application/json`. `--allow-origin` was tried with a browser extension in Chromium on Linux.

On the same computer, [`multimodal run`](cli.md#manage-models) uses a running server instead of loading the model again.

A model loads on its first request, and that answer has a `Server-Timing: load;dur=` header with the milliseconds that loading took. `--keep-alive` controls how long a model stays loaded after its last request. The default is `5m`. Use `--keep-alive 0` to unload it as soon as it goes idle. `--set key=value` gives a setting that is read when a model loads, such as `lanes=8`, to every served model that has it; a request that loads the model with its own value wins. `--max-memory` defaults to `24GB`, or to this computer's memory when that is less (with NVIDIA or AMD GPUs, the larger of main memory and the memory of all the GPUs it can use; on a Mac, what its GPU can use, two thirds of 8 to 32 GB), and counts each model's estimate (the size of its files if missing, at least `1GB`) plus `0.5GB` per runner. A model that fills the free GPU memory may take more than its estimate; its page says whether a `--max-memory` that you give limits that. When space is needed, the least recently used idle model unloads first. If a runner runs out of memory during startup, or exits during startup with idle runners present, the server unloads all idle runners and retries once. A runner that runs out of memory during a request is not kept: the next request unloads the idle ones and starts it again.

Requests wait in FIFO order for their model and precision until served or disconnected, with HTTP 429 and `Retry-After: 1` when 512 requests are already waiting server-wide.

Models that do not fit under `--max-memory` together take turns. A request for a model that has no room waits until the models at work have finished their requests, and new requests for those wait behind it. A model that had to load for its turn takes new requests for at least as long as loading took, unless it has nothing to do for 0.25 seconds. Models that fit are not held up. If a request has waited 5 minutes for memory, it gets HTTP 503 with the code `memory_busy` and `Retry-After: 1`. A live WebSocket session keeps its model until it ends. Raise `--max-memory` to keep more models loaded if your device has the memory.

## Choose the hardware

On the page, **Run on** (in a model's settings and on the Models screen) offers Automatic, each graphics card and the processor. It offers only what this installation can run that model on. A program names the same in `device`, such as `cpu`, `cuda:1`, `rocm:0` or `metal`:

```sh
curl -fsS http://127.0.0.1:8000/v1/audio/speech -H 'Content-Type: application/json' \
  -d '{"model":"kokoro","input":"Hello","device":"cpu","response_format":"wav"}' -o hello.wav
```

`device` is a field of a JSON body or a form. For a WebSocket, put it in the first message with the model, or in the URL: when the URL has `?model=`, `device` has to be in the URL too. Without it, or with `auto`, the server chooses as it did before, and one request's choice does not change the next one's.

A server that was started with `--device` keeps to it: that device is the only one offered, and a request that names another is refused.

The server keeps one copy of a model per device, and each counts against `--max-memory`, which is one total for all devices. So the first request on other hardware loads the model again. The copy that was there stays loaded until `--keep-alive` ends, the memory is needed, or you unload it. Another device can have another default precision, which needs its own download.

Add `"offload":"8GB"` to an image or video request to use less graphics memory: what does not fit waits in main memory, which is slower. Sizes are rounded down to whole GB. A change loads the model again. `offload` in `GET /v1/models` is a size that helps, for the models that have one. A request cannot use more than the server's own [`--offload`](cli.md) and `--max-memory`.

With `CUDA_VISIBLE_DEVICES` set, only the NVIDIA cards that it lists are offered; Radeon cards are not offered by name while it, `HIP_VISIBLE_DEVICES`, `ROCR_VISIBLE_DEVICES` or `GPU_DEVICE_ORDINAL` is set.

## Health and models

```sh
curl -fsS http://127.0.0.1:8000/health
```

```json
{"status":"ok"}
```

```sh
curl -fsS http://127.0.0.1:8000/v1/models
curl -fsS http://127.0.0.1:8000/v1/models/kokoro
curl -fsS http://127.0.0.1:8000/v1/system
curl -fsS 'http://127.0.0.1:8000/v1/audio/voices?model=kokoro'
```

`GET /v1/models/loaded` lists the models the server holds: `id` (`model:precision`), the `device` that this copy is on, `memory_gb` as counted against `--max-memory`, `ram_gb` as the main memory its process uses now (left out while unknown, such as during a load), `state` (`loading`, `idle`, `busy`, `unloading` or `exited`), `offload` if a request set it and, when idle, `expires_in` seconds. `POST /v1/models/unload` with `{"model":"kokoro"}` or `{"model":"kokoro:f32"}` unloads the idle ones and answers `{"unloaded":["kokoro:f32"],"busy":[]}`; a busy model stays loaded and is named in `busy`. Add `"device"`, named as in a request that runs the model, to unload only the copy on that hardware. `multimodal ps` and `multimodal stop` call these routes.

`GET /v1/models` lists the catalog with each model's `kind` and `tasks`, and marks downloaded models with `pulled` and `pulled_precisions`. Video models have `generates_audio`, true for those that make sound. `default_precision` is the model's default on this device, and `precision` is the one a request gets when it names none: the default, or if it is not downloaded, the largest downloaded one that is smaller and runs on the device. `device` is where the model runs when a request names [no hardware](#choose-the-hardware): `cpu`, `cuda:0`, `rocm:0` or `metal`. `devices` lists what a request can name for this model. With `?device=cpu` the list shows every model as that device sees it. Each entry in `precisions` has an `id`, `available` on this device, `missing_runner` when the device could run it but the installed package lacks the engine, its own `device` when the server runs it somewhere else than the model's `device`, `download_bytes` with `missing_bytes`, the part that is not on this computer yet (or `needs_conversion`, with `prepared`, which is true once it is converted for this device), `partial_bytes` when a download of it is running or stopped part-way (the bytes of it on disk that no downloaded model uses; `DELETE /v1/models/{id}` removes them, but keeps a file that another stopped download also has), and `memory_gb` when known, with `minimum_memory_gb` for a model that also runs in less. `changes_video` is true where the model can change a part of a video. `text_encoder` names the text encoder that an image model loads when a request names none, and `text_encoders` has these sizes for each one it can load, with `pulled`. `GET /v1/models/{id}` returns the model's supported tasks, inputs, parameters, output formats, and precisions. `GET /v1/audio/voices` lists preset voices as `{"voices":[{"id":"af_heart","name":"af_heart"}]}`, for one model with `?model=` or for every downloaded speech model without it. Pass `?model=` when more than one speech model is downloaded, since a voice belongs to its model. Voices you saved are listed with `"saved":true` for models that copy a voice. For inference requests, use `model:precision` to select a precision, or pass the model ID on its own to use the one shown as `precision`. Pull a precision before requesting it.

`GET /v1/audio/models` lists speech models for Open WebUI as `{"models":[{"id":"kokoro"}]}`. It respects `--models` and includes models that have not been downloaded yet.

`GET /v1/system` describes the computer in GB, so that a client can tell what fits. `device` is the one that the server started with, and `devices` lists all that a request can name. `virtual_gpu` is there in a macOS virtual machine whose GPU cannot run the models: they run on the CPU, and `metal` is refused. What cannot be read is left out, `memory_gb` is there for graphics cards with their own memory and for the GPU of a Mac, which can use that much of the main memory, `offload` when the server was started with `--offload`, `cloud` with the address set in `MULTIMODAL_CLOUD_URL`, and `waitlist` with the address that the page's [Cloud invite form](ui.md#kittenml-cloud) sends to. `MULTIMODAL_CLOUD_WAITLIST=0` turns the form off. The route follows the access rule of the download routes below.

```json
{"device":{"id":"cuda:0","memory_gb":25.76,"name":"NVIDIA GeForce RTX 4090"},"devices":[{"id":"cuda:0","memory_gb":25.76,"name":"NVIDIA GeForce RTX 4090"},{"id":"cpu","name":"AMD Ryzen 9 7950X 16-Core Processor"}],"disk_free_gb":812.4,"models_gb":41.02,"ram_gb":67.19}
```

`GET /v1/requests` lists the last 100 requests that used a model or were refused, newest first: when each started, its route, model, status, time in milliseconds, and the error if there was one. `loaded` is true when the model had to load first. An answer that broke off after it began keeps status 200 and has an `error` and a `code`, with a `hint` when memory ran out. Texts, sounds and pictures are not kept. The route follows the access rule of the download routes below.

```json
{"data":[{"loaded":false,"method":"POST","model":"kokoro:f32","ms":412.7,"path":"/v1/audio/speech","status":200,"time":1798000000000}],"object":"list"}
```

### Download and delete models

```sh
curl -fsS http://127.0.0.1:8000/v1/models/pull -H 'Content-Type: application/json' -d '{"model":"kokoro:f32"}'
curl -fsSN http://127.0.0.1:8000/v1/events
curl -fsS -X DELETE http://127.0.0.1:8000/v1/models/kokoro:f32
```

`POST /v1/models/pull` starts a download, or joins one that is already running, and answers at once. Downloads keep going when the client disconnects and run one after another. `POST /v1/models/pull/cancel` with the same body stops one and keeps the part already downloaded, so the next pull resumes.

`GET /v1/events` streams changes as server-sent events, starting with the loaded models and the current state of every download:

```text
data: {"models":[{"id":"kokoro:f32","memory_gb":1.8,"object":"model","ram_gb":0.9,"state":"idle"}],"type":"loaded"}
data: {"attempt":1,"done":116391936,"model":"kokoro:f32","state":"downloading","total":365758240,"type":"pull"}
```

For a `pull`, `state` is `queued`, `downloading`, `cancelling`, `cancelled`, `done` or `failed`, and a failed download has an `error` with a `message` and a `hint`. `retrying` is `true` while there is no connection and the download is tried again. `done` and `total` are bytes, and `total` is 0 when unknown. `attempt` goes up each time the download is queued again.

The server that a model run leaves open for its page first sends `{"type":"temporary"}`: it ends five minutes after its page is closed.

`DELETE /v1/models/{model:precision}` deletes the weights like `multimodal rm`. A model that is loaded or downloading is refused with HTTP 409.

These four routes work only while the server listens on a loopback address, and refuse web pages from any other address, including another local port.

### Save a voice

For models that copy a voice, save the recording once and then use its name as `voice`.

```sh
curl -fsS http://127.0.0.1:8000/v1/audio/voices \
  -F name=anna -F audio_sample=@anna.mp3 -F 'text=The words Anna says in the recording.'
curl -fsS http://127.0.0.1:8000/v1/audio/speech -H 'Content-Type: application/json' \
  -d '{"model":"qwen3-tts-base","input":"Hello","voice":"anna","response_format":"wav"}' -o hello.wav
```

Use 5 to 30 seconds of one person, and at most 60. `text` is optional, but most models copy better with it and some need it. `GET /v1/audio/voices/anna` returns its `text`, `GET /v1/audio/voices/anna/audio` returns the recording and `DELETE /v1/audio/voices/anna` deletes the voice. These four routes follow the same access rule as downloads. With a network `--host`, saved voices are not listed and cannot be used. The [command line](cli.md#saved-voices) uses the same voices.

## POST /v1/generate

This endpoint takes a `model` and accepts `task`, `prompt`, `inputs` by role, and `params` by name. Supply inputs such as images or audio as base64 strings or public URLs. Check `/v1/models/{id}` for accepted tasks, input roles, and parameters. For speech and transcripts, a parameter left out gets the default listed there. A parameter also goes by the name of its field on the model-specific route, such as `num_frames` for `frames`. The response matches the model-specific route below.

```sh
curl -fsS http://127.0.0.1:8000/v1/generate \
  -H 'Content-Type: application/json' \
  -d '{"model":"kokoro","task":"tts","prompt":"Hello","params":{"response_format":"wav"}}' \
  -o hello.wav
```

## POST /v1/audio/speech

Send JSON with `model` and `input`. Optional fields include `voice`, `language`, `speed`, `seed`, `stream`, and a model-specific `control` object. Supported models also accept sampler fields such as `temperature`, `top_p`, `top_k`, `max_tokens` and `cfg_scale`. For cloning on supported models, send `reference_audio_b64` and, when required, `reference_text` at the top level.

`response_format` accepts `wav`, `pcm`, `mp3` (default), `opus`, `aac` and `flac`. The release includes FFmpeg for formats the model cannot encode directly. A build from source uses the FFmpeg on `PATH`. The speech body limit is 9 MiB. The overall request body limit is 25 MiB, except for [recordings](#post-v1audiotranscriptions).

```sh
curl -fsS http://127.0.0.1:8000/v1/audio/speech \
  -H 'Content-Type: application/json' \
  -d '{"model":"kokoro","input":"Hello","voice":"af_heart","response_format":"wav"}' \
  -o hello.wav
```

`[pause:1.5s]` or `[pause:500ms]` in `input` leaves that much silence, on top of the pause that the model makes at the end of a sentence. The model speaks the text before and after it as two texts, and between them it can answer other requests that wait. A pause can be at most 60 seconds long, and all pauses of a text at most 10 minutes. It works for every speech model on this route, not over WebSocket.

`[voice:am_michael]` in `input` changes the voice for the words after it, up to the next such mark. `voice` reads what comes before the first one. It works on this route for every model with voices of its own. An unknown voice gets a 400 before any sound is made. Saved voices cannot be named this way. OpenAI's voice names, such as `alloy`, are accepted: a model without that voice uses its default one.

## POST /v1/audio/transcriptions

Send multipart `file` and `model`. Optional fields are `language`, `prompt`, `temperature` (0–1), `stream` and a model-specific JSON object in `control`. `response_format` accepts `json` (default), `text`, `verbose_json`, `srt` and `vtt`, and `rttm` for who speaks when. Subtitles (`srt`, `vtt`) have lines of one or two rows that fit on a screen. Most models time only whole sentences or longer passages, so a line inside one is timed by the pauses in the recording and the length of its text, and can be off by about a second. With `verbose_json`, request supported word or segment timestamps using `timestamp_granularities[]`. With word timestamps, `srt` and `vtt` have one cue per word if the model returns word times. `diarizer=nemotron-3-diarization` adds who spoke, with models whose settings list it: `json` and `verbose_json` carry `speaker` in each of `segments`, `text` has a line per turn, `srt` and `vtt` start each cue with the speaker, and `rttm` has a line for each of `segments`. It needs a whole recording, so no `stream`, and the server's platform must be one the diarization model runs on. The bundled FFmpeg decodes compressed audio. A recording can be up to 4 hours long and 256 MiB large, or 25 MiB when the server listens on a network address.

`vad=true` finds the parts of the recording with speech and gives the model only those, so that it makes up fewer words for silence and noise. Times still count from the start of the recording, and one without speech gets an empty text. Pauses of less than two seconds stay in. It works with every speech recognition model. Models that take live audio can also use it [turn by turn](#websocket-speech-and-live-transcription). With `vad=true`, `vad_threshold` sets the speech threshold from 0 to 1 (default 0.5). WeSpeaker keeps its own detector settings.

A model that reports who spoke returns one segment per speaker turn with a `speaker` field. With `stream=true` it sends each turn as a `transcript.text.segment` event instead of text deltas. If its `control` asks for frame probabilities, they come in a top-level `frame_probabilities` field of `verbose_json`, or of the stream's final event.

To transcribe up to 16 recordings in one request, repeat `file`. The response lists one transcript per file in upload order: `{"transcripts":[{"file":"a.wav","text":"..."}]}` for `json`, or one line per file for `text`. Other formats, `stream` and timestamps take one file.

## POST /v1/audio/translations

Send the same multipart fields to translate speech into English with a model that supports translation.

## Image and video

All three routes take a JSON `prompt` and `model`. Optional fields include `size` as `WIDTHxHEIGHT` or `width` and `height`, `steps`, `seed`, `guidance_scale` and `negative_prompt`. `response_format` is `b64_json`. The image routes make 1 to 10 images with `n`; a video request makes one. See the model guides for the settings of each model and their limits.

`seed:-1` picks a random seed. The `effective` object of the response lists the settings that were used, with the seed. With `n`, each image gets the next seed: `data` lists every image as `b64_json` with its `seed`, and `image_b64` is the first. To make one of them again, send its `seed` without `n`. A field that the route does not use gets a 400 that names it and lists the accepted ones.

A PNG from the image routes keeps the model, prompt and settings inside, as JSON in an `iTXt` text chunk named `multimodal`. Send `embed_settings:false` to leave them out. Videos do not keep them.

Add `stream:true` to follow the steps. The answer is then a list of server-sent events: one with `step` 0 when the prompt has been read and the first step starts, one after each step, and one with the result in `b64_json`, or one for each image of `n`, with its `seed`. The steps count over all the images. Video steps shorter than 0.1 s can share one event:

```text
data: {"step":3,"steps":16,"type":"image_generation.progress"}
data: {"b64_json":"...","created_at":1797940000,"format":"png","type":"image_generation.completed"}
```

The names start with `image_edit` for edits and `video_generation` for clips. A request that fails before its first step gets an HTTP error, and one that fails later ends with an `error` event. On NVIDIA cards under WSL2 `step` can start again at 0: then the first run got stuck beside another program, and [the clip is made again](models/ltx.md). Closing the connection stops the work.

### POST /v1/images/generations

Returns a PNG in `image_b64`, repeated as `data[0].b64_json` for OpenAI clients. Some models accept `boxes`, `flow_shift`, `sigmas` or `prompt_upsampling`. `size:"auto"` leaves the size to the model. For OpenAI clients, both image routes take `output_format:"png"` and `output_compression:100`, and ignore `user`, `quality`, `style`, `background`, `moderation` and `input_fidelity`.

### POST /v1/images/edits

Send `image` as a base64 PNG or JPEG, or as an ordered array of up to 10 of them. OpenAI clients can upload `multipart/form-data` instead, with one `image` file or several `image[]` files. JPEG EXIF orientation is applied. A request holds about 18 MiB of images, uploaded or as base64, and an image up to 64 megapixels; one with a side over 4096 pixels is scaled down to that first. Models with inpainting ([Z-Image](models/z-image.md#image-to-image-and-inpainting), [FLUX.2 Klein](models/flux2.md#inpainting)) also take `mask` and `strength`; the others refuse a mask. Some models accept `output_resolution`.

### POST /v1/clips and /v1/videos

`/v1/videos` is an alias for `/v1/clips`. The response contains an MP4 in `video_b64`. Set `num_frames` and `fps` for clip length. Send `image` for a first-frame guide; it and `end_image` take base64 PNG or JPEG. Where supported, `end_image` guides the last frame and `audio_reference` is a base64 WAV with optional `audio_start_time` in seconds. To redo part of a video, send it as a base64 `video_reference` with `retake_start_time` and `retake_end_time` in seconds ([LTX](models/ltx.md)). The server infers `task` from the references. For generated audio where supported, set `audio` to true. See the model guides for the references and settings each model accepts.

## Streaming

With a model that supports live output, the server forwards chunks as the model produces them. For speech, set `stream:true` and `response_format:"pcm"` for chunked audio. Add `stream_format:"sse"` for server-sent events containing audio deltas and a done event. For uploaded transcription, set the multipart field `stream=true` for server-sent events. With `timestamp_granularities[]`, the final `transcript.text.done` event also has `segments`, and `words` if you asked for words.

```sh
curl -fsSN http://127.0.0.1:8000/v1/audio/speech \
  -H 'Content-Type: application/json' \
  -d '{"model":"kokoro","input":"Hello","response_format":"pcm","stream":true,"stream_format":"sse"}'
```

For speech models that support NDJSON, send `Accept: application/x-ndjson` and include the native `sample_rate`, `channels:1`, `encoding:"pcm_s16le"`, `stream:true`, an integer `seed` and a `settings` object. The response contains `metadata`, base64 PCM in `audio` events and a `final` object. Use regular JSON for cloning.

### WebSocket speech and live transcription

Use a WebSocket client and wait for `session.created` before sending input.

- `GET /v1/audio/speech/stream`. Send `{"type":"speech.create","model":"kokoro","input":"Hello","voice":"af_heart"}` for a complete input. With a model whose guide lists text in pieces, such as [KittenTTS](models/kittentts.md#text-in-pieces), send `session.config` with the model and voice, then `input_text.append` with each `text` fragment. Send `input_text.commit` to commit buffered text and `input_text.done` to end input. The server sends binary audio and a `speech.done` event.
- `GET /v1/audio/transcriptions/stream`. Use a model whose guide lists live audio to get text while you speak. Send `{"type":"session.config","session":{"model":"MODEL"}}` with its ID. The session also accepts `language`, `prompt`, a model-specific `control` object and supported `timestamp_granularities` as an array. Send binary mono float32 little-endian PCM at 16 kHz, followed by `{"type":"input_audio.done"}`. Read `transcript.text.delta`, `transcript.text.snapshot` (replacement text), and `transcript.text.done`. A model that reports who spoke sends a `transcript.text.segment` event when a speaker turn ends, and `transcript.text.segment.partial` with the turn so far while someone is still talking. Send `{"type":"cancel"}` or close the socket to cancel.

A live transcription can go on for hours. If the model takes a limited length of audio at once, such as 60 seconds, the server moves on to the next part at a quiet moment and returns one text. A model that writes only at the end of a part gets parts of at most 20 seconds, so its words appear sooner, or 30 seconds while it is behind the speaker. You can send audio faster than it was spoken, up to 10 minutes ahead of the model, or 30 minutes with [Moonshine](models/moonshine.md).

For a voice assistant, add `"vad":true` to the session. The server then finds the turns in the audio, and the model hears nothing in between, so it makes up fewer words for silence and noise. A turn ends after a pause of 0.7 seconds, and its text comes right away. Set another pause with `silence_ms`, from 200 to 5000. Set the speech threshold with `vad_threshold`. The session gets three more events, with times from the start of the session:

```text
{"type":"input_audio.speech_started","audio_start_ms":2608}
{"type":"input_audio.speech_stopped","audio_end_ms":5456}
{"type":"transcript.text.turn","start":2.608,"end":5.456,"text":"What is the weather like today?"}
```

`input_audio.speech_started` is the moment to stop an answer that is playing. A short pause makes answers faster but splits sentences, and a model writes less exactly when it hears only a part of a sentence.

### OpenAI Realtime transcription

`GET /v1/realtime` is an OpenAI Realtime API transcription session, so a client written for it, such as the OpenAI SDK, only needs another address and a model with live audio. To try it with a recording `speech.wav`, start `multimodal serve`, save the script below as `transcribe.py`, and run the commands below. They need `ffmpeg`, and on Ubuntu `python3-venv` (`sudo apt install ffmpeg python3-venv`).

```sh
multimodal pull whisper-turbo
python3 -m venv venv
. venv/bin/activate
pip install "openai[realtime]"
ffmpeg -i speech.wav -f s16le -ac 1 -ar 24000 speech.pcm
python transcribe.py
```

```python
# transcribe.py
import base64
from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:8000/v1", api_key="none")
with client.realtime.connect(extra_query={"intent": "transcription"}) as connection:
    connection.session.update(session={
        "type": "transcription",
        "audio": {"input": {"transcription": {"model": "whisper-1"}, "turn_detection": None}},
    })
    with open("speech.pcm", "rb") as audio:
        while chunk := audio.read(48000):  # one second
            connection.input_audio_buffer.append(audio=base64.b64encode(chunk).decode())
    connection.input_audio_buffer.commit()
    for event in connection:
        if event.type == "conversation.item.input_audio_transcription.completed":
            print(event.transcript)
            break
        if event.type == "error":
            raise SystemExit(event.error.message)
```

`"turn_detection": null` means that the client ends each turn with a commit. Leave it out for server VAD, the default: the server ends a turn at a pause and sends its text, so a client that streams a microphone only reads events. A new `turn_detection` object resets any omitted threshold and silence duration to their defaults.

The server takes these events:

| Event | What you can set |
|---|---|
| `session.update` | `session.type` `"transcription"`. In `audio.input`: `transcription` with `model`, `language` and `prompt`; `turn_detection` `server_vad` with `silence_duration_ms` from 200 to 5000 (default 500) and `threshold` from 0 to 1 (default 0.5), or `null`; `format` `audio/pcm` at 24000 Hz. Send it before audio, or after a commit. |
| `input_audio_buffer.append` | `audio`: 16-bit mono PCM at 24 kHz in base64, at most 8 MiB in one event |
| `input_audio_buffer.commit` | ends the turn |
| `input_audio_buffer.clear` | drops the audio of the turn |

It sends `session.created`, `session.updated`, `input_audio_buffer.speech_started`, `speech_stopped`, `committed` and `cleared`, `conversation.item.input_audio_transcription.delta`, `completed` and `failed`, and `error`. A model that writes while it hears sends `delta` events during the turn; other models send the text when the turn ends. A delta cannot take a word back, so if a model changes one, the transcript in `completed` is the right one.

Any other event, such as `response.create`, gets an `error` with the code `unsupported_event`, and the session goes on. There are no conversation sessions, `semantic_vad`, G.711 audio or log probabilities. `noise_reduction`, `prefix_padding_ms` and `include` are accepted and change nothing.

## Errors

HTTP errors have an `error` object with a human-readable `message`, a `hint` for what to do next, and a machine-readable `code`. Invalid requests return 400, unknown model IDs return 404, and models that need to be pulled or cannot load return 503. An upload that stands still for 60 seconds returns 408 with the code `upload_timeout`. `runner_unavailable` and `runner_out_of_memory` say that the model has stopped, and the next request loads it again.

```sh
curl -sS -w '\nHTTP %{http_code}\n' http://127.0.0.1:8000/v1/models/unknown
```

```text
{"error":{"code":"model_not_found","hint":"see: multimodal list --all","message":"no model named 'unknown'"}}
HTTP 404
```
