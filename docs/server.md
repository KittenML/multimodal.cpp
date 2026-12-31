# HTTP API

After [installing Multimodal.cpp](install.md), pull a model and start the server.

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

In another terminal, request a WAV file.

```sh
curl -fsS http://127.0.0.1:8000/v1/audio/speech \
  -H 'Content-Type: application/json' \
  -d '{"model":"kokoro","input":"Hello","response_format":"wav"}' \
  -o hello.wav
```

The [local page](ui.md) is at the same address. OpenAI clients use `http://127.0.0.1:8000/v1` and any text as the API key; see [Use it from other apps](apps.md).

The page can download models, make speech, pictures and videos, and turn recordings into text. It works offline and shows the command and API request behind each result.

| Route | What it does |
|---|---|
| [`POST /v1/audio/speech`](#post-v1audiospeech) | Text to speech |
| [`POST /v1/audio/transcriptions`](#post-v1audiotranscriptions) | Speech to text |
| [`POST /v1/audio/translations`](#post-v1audiotranslations) | Speech to English text |
| [`POST /v1/images/generations`](#post-v1imagesgenerations) | Text to image |
| [`POST /v1/images/edits`](#post-v1imagesedits) | Change an image |
| [`POST /v1/clips`](#post-v1clips-and-v1videos) | Video |
| [`POST /v1/generate`](#post-v1generate) | Any model, with one form of request |
| [`GET /v1/audio/speech/stream`](#websocket-speech-and-live-transcription) | Speech over WebSocket |
| [`GET /v1/audio/transcriptions/stream`](#websocket-speech-and-live-transcription) | Live transcription over WebSocket |
| [`GET /v1/realtime`](#openai-realtime-transcription) | Live transcription for OpenAI Realtime clients |
| [`/v1/models`, `/v1/system` and others](#health-and-models) | Models, downloads, voices and status |

## Options

| Option | What it does | Default |
|---|---|---|
| `--host ADDRESS` | Address to listen on. `0.0.0.0` lets other computers in | `127.0.0.1` |
| `--port PORT` | Port, 1 to 65535 | `8000` |
| `--models A,B` | Serve only these models | all |
| `--device DEVICE` | Run everything on `cpu`, `cuda:N`, `rocm:N`, `metal` or `iphone` | chosen for each model |
| `--offload auto\|none\|SIZE` | GPU memory for a model: `none` keeps all of it on the GPU, `auto` moves parts to main memory only when free GPU memory is too small, and a size such as `8GB` is a limit | depends on the model |
| `--text-encoder NAME` | Another text encoder, for models that list some in `multimodal show` | the model's own |
| `--threads N` | CPU threads | chosen for each model |
| `--keep-alive TIME` | How long an idle model stays loaded, such as `30s`, `5m` or `1h`. `0` unloads at once | `5m` |
| `--max-memory SIZE` | Memory for all loaded models together, such as `16GB` | `24GB`, or what a smaller computer has |
| `--set KEY=VALUE` | A setting that is read when a model loads, such as `lanes=8`. Repeat for more | none |
| `--allow-origin ORIGIN` | Let one web page or browser extension use the API. Repeat for more | none |
| `--no-ui` | Turn off the local page | page on |
| `--quiet`, `--verbose` | Print less, or print requests and logs too | |

| Environment variable | What it does |
|---|---|
| `MULTIMODAL_REQUEST_TIMEOUT` | Seconds until a request stops. Default: four hours |
| `MULTIMODAL_HOME` | Folder for models and voices. See [Files and offline use](cli.md#files-and-offline-use) |
| `MULTIMODAL_CLOUD_WAITLIST` | `0` turns off the page's [Cloud invite form](ui.md#kittenml-cloud) |
| `MULTIMODAL_CLOUD_URL` | Address that `GET /v1/system` returns in `cloud` |

### Access from elsewhere

The server has no passwords. For authenticated remote access, use a reverse proxy.

| Who calls | What to do |
|---|---|
| Another computer | Start with `--host 0.0.0.0` |
| A web page on this computer, such as `http://localhost:3000` | Nothing |
| A browser extension, or a page from another address | `--allow-origin chrome-extension://EXTENSION_ID`, with the exact origin. That page uses your computer, so name only pages you trust. It cannot manage models or use your saved voices |
| An app in a Docker Desktop container | Use `http://host.docker.internal:8000/v1` |
| A reverse proxy on this computer | Send `Host: 127.0.0.1:8000` |

### Loading and memory

- A model loads on its first request. That answer has a `Server-Timing: load;dur=` header with the milliseconds.
- When space is needed, the least recently used idle model unloads first.
- Models that do not fit under `--max-memory` together take turns: a request waits until the loaded models have finished theirs, for up to 5 minutes.
- An open WebSocket keeps its model loaded.
- `--max-memory` counts each model's estimate (the size of its files if it has none, at least 1 GB) plus 0.5 GB.
- Requests for one model are served in order.
- If a model runs out of memory while loading, the server unloads idle models and tries once more. After running out during a request, it starts again with the next one.

## Choose the hardware

Add `device` to a request to choose where it runs: `cpu`, `cuda:1`, `rocm:0` or `metal`. Leave it out, or send `auto`, to let the server choose.

```sh
curl -fsS http://127.0.0.1:8000/v1/audio/speech -H 'Content-Type: application/json' \
  -d '{"model":"kokoro","input":"Hello","device":"cpu","response_format":"wav"}' -o hello.wav
```

- It is a field of the JSON body or form. For a WebSocket, send it in the first message, or in the URL if the URL has `?model=`.
- A server started with `--device` refuses any other device.
- Each device holds its own copy of a model, and each copy counts against `--max-memory`.
- With `CUDA_VISIBLE_DEVICES` set, you can name only the NVIDIA cards that it lists.
- Radeon cards cannot be named while `CUDA_VISIBLE_DEVICES`, `HIP_VISIBLE_DEVICES`, `ROCR_VISIBLE_DEVICES` or `GPU_DEVICE_ORDINAL` is set.

## Health and models

```sh
curl -fsS http://127.0.0.1:8000/v1/models/kokoro
```

| Route | What it returns |
|---|---|
| `GET /health` | `{"status":"ok"}` |
| `GET /v1/models` | Every model. `?device=cpu` shows them as that device sees them |
| `GET /v1/audio/models` | Speech models, in the form that Open WebUI reads. Also those not downloaded yet |
| `GET /v1/models/{id}` | One model, with its tasks, inputs, settings, output formats and precisions |
| `GET /v1/models/loaded` | Loaded models |
| `POST /v1/models/unload` | Unloads `{"model":"kokoro"}` or `{"model":"kokoro:f32"}`, on one `device` if you name it. Returns the models in `unloaded` and `busy` |
| `GET /v1/audio/voices?model=kokoro` | Voices of a model. Yours have `"saved":true` |
| `GET /v1/system` † | Devices, memory and disk space in GB. `virtual_gpu` says that a virtual Mac uses the CPU, because its GPU cannot run the models |
| `GET /v1/requests` † | The last 100 requests, with time, status and error. Never the text, sound or pictures |

† Only from this computer: not with a network `--host`, from a container, or from a web page of another address or port.

In a request, name a model as `kokoro` or, to choose its precision, `kokoro:f32`. Pull it first.

Fields of a model in `/v1/models`:

| Field | Meaning |
|---|---|
| `id`, `name`, `kind`, `tasks` | Which model it is and what it can do |
| `pulled`, `pulled_precisions` | What is on this computer |
| `default_precision` | The model's default on this device |
| `precision` | What a request gets when it names none: the default or, if that is not downloaded, the largest smaller one that is |
| `device`, `devices` | Where it runs, and what a request can name |
| `license`, `gated` | Its licence, and if you must accept it on Hugging Face first |
| `generates_audio` | Video models: makes sound |
| `changes_video` | Can change a part of a video |
| `text_encoder`, `text_encoders` | The text encoder that it loads, and the others that a request can name in `text_encoder` |
| `precisions[].available` | Runs on this device |
| `precisions[].missing_runner` | The device could run it, but the installed package has no engine for it |
| `precisions[].download_bytes`, `missing_bytes`, `partial_bytes` | Size, what is still missing, and what a stopped download left |
| `precisions[].needs_conversion`, `prepared` | Must be converted on this computer, and is it done |
| `precisions[].memory_gb`, `minimum_memory_gb` | Memory it uses, and the least it runs in |

Fields of a model in `/v1/models/loaded`:

| Field | Meaning |
|---|---|
| `id`, `device` | `model:precision` and where this copy is |
| `memory_gb` | Counted against `--max-memory` |
| `ram_gb` | Main memory in use now |
| `state` | `loading`, `idle`, `busy`, `unloading` or `exited` |
| `expires_in` | Seconds until an idle model unloads |

### Download and delete models

```sh
curl -fsS http://127.0.0.1:8000/v1/models/pull -H 'Content-Type: application/json' -d '{"model":"kokoro:f32"}'
curl -fsSN http://127.0.0.1:8000/v1/events   # Ctrl+C ends it
```

| Route † | What it does |
|---|---|
| `POST /v1/models/pull` | Starts a download and answers at once. It goes on when you disconnect |
| `POST /v1/models/pull/cancel` | Stops it, with the same body. The next pull goes on from there |
| `DELETE /v1/models/{model:precision}` | Deletes the files. Unload the model, or stop its download, first |
| `GET /v1/events` | Reports loaded models and downloads as server-sent events |

```text
data: {"models":[{"id":"kokoro:f32","memory_gb":1.8,"object":"model","ram_gb":0.9,"state":"idle"}],"type":"loaded"}
data: {"attempt":1,"done":116391936,"model":"kokoro:f32","state":"downloading","total":365758240,"type":"pull"}
```

The `state` of a download is `queued`, `downloading`, `cancelling`, `cancelled`, `done` or `failed`. `done` and `total` are bytes. A failed one has an `error`. `retrying` is `true` while there is no connection.

A server that `multimodal run` left open for its page first sends `{"type":"temporary"}`. It ends five minutes after the page is closed.

### Save a voice

Save a recording once, then use its name as `voice` with every model that copies voices.

```sh
multimodal pull qwen3-tts-base
curl -fsS http://127.0.0.1:8000/v1/audio/voices \
  -F name=anna -F audio_sample=@anna.mp3 -F 'text=The words Anna says in the recording.'
curl -fsS http://127.0.0.1:8000/v1/audio/speech -H 'Content-Type: application/json' \
  -d '{"model":"qwen3-tts-base","input":"Hello","voice":"anna","response_format":"wav"}' -o hello.wav
```

Use 5 to 30 seconds of one person, at most 60. `text` is optional, but most models copy better with it and some need it.

| Route † | What it does |
|---|---|
| `POST /v1/audio/voices` | Saves a voice |
| `GET /v1/audio/voices/{name}` | Returns its `text` |
| `GET /v1/audio/voices/{name}/audio` | Returns the recording |
| `DELETE /v1/audio/voices/{name}` | Deletes the voice |

The [command line](cli.md#saved-voices) uses the same voices. With a network `--host`, saved voices cannot be used.

## POST /v1/generate

This endpoint takes any model. For speech and transcripts, a setting that you leave out has the default from `/v1/models/{id}`. The response matches the model-specific route below.

```sh
curl -fsS http://127.0.0.1:8000/v1/generate \
  -H 'Content-Type: application/json' \
  -d '{"model":"kokoro","task":"tts","prompt":"Hello","params":{"response_format":"wav"}}' \
  -o hello.wav
```

| Field | Value |
|---|---|
| `model` | Required |
| `task` | One of the model's `tasks`. Left out, it follows from the inputs |
| `prompt` | Text to speak, or what to draw |
| `inputs` | Files by role, each as base64 or a public URL |
| `params` | Settings by name, such as `voice` or `stream` |
| `device`, `preview` | As on the other routes, beside `params` |

Check `/v1/models/{id}` for accepted tasks, input roles and parameters.

## POST /v1/audio/speech

```sh
curl -fsS http://127.0.0.1:8000/v1/audio/speech \
  -H 'Content-Type: application/json' \
  -d '{"model":"kokoro","input":"Hello","voice":"af_heart","response_format":"wav"}' \
  -o hello.wav
```

Send JSON with `model` and `input`.

| Field | Value | Default |
|---|---|---|
| `model` | Required | |
| `input` | Text to speak. Required | |
| `voice` | A preset or saved voice. OpenAI names such as `alloy` also work | the model's own |
| `response_format` | `mp3`, `wav`, `pcm`, `opus`, `aac` or `flac` | `mp3` |
| `speed` | 0.25 to 4. Many models take a smaller range | 1 |
| `language` | Language code, for models with several | the model's own |
| `instructions` | How to speak, for models that follow instructions | |
| `seed` | 0 or more, to repeat a take | the model's own |
| `stream` | `true` sends the sound while it is made. See [Streaming](#streaming) | `false` |
| `stream_format` | `audio`, or `sse` for server-sent events | `audio` |
| `reference_audio_b64` | Recording to copy a voice from, in base64 | |
| `reference_text` | The words in that recording. Some models need it | |
| `x_vector_only` | Copy only the sound of the voice, without `reference_text` (Qwen3-TTS Base) | `false` |
| `temperature`, `top_p`, `top_k`, `min_p`, `max_tokens`, `repetition_penalty`, `cfg_scale` | Sampling settings, for models that have them | the model's own |
| `control` | JSON object with settings of one model. See its page | |

Marks inside `input`, not over WebSocket:

| Mark | What it does |
|---|---|
| `[pause:1.5s]`, `[pause:500ms]` | Silence, up to 60 seconds each and 10 minutes in all |
| `[voice:am_michael]` | Another preset voice from here on. Not for saved voices |

## POST /v1/audio/transcriptions

```sh
multimodal pull whisper-large-v3-turbo
curl -fsS http://127.0.0.1:8000/v1/audio/transcriptions \
  -F model=whisper-large-v3-turbo -F file=@hello.wav
```

Send multipart `file` and `model`. A recording can be sound or video, up to 4 hours and 256 MiB, or 25 MiB with a network `--host`.

| Field | Value | Default |
|---|---|---|
| `model` | Required | |
| `file` | The recording. Required | |
| `response_format` | `json`, `text`, `verbose_json`, `srt`, `vtt`, or `rttm` for who speaks when | `json` |
| `language` | Language code | the model's own |
| `prompt` | Words or names to expect, for models that take a prompt | |
| `timestamp_granularities[]` | `word` or `segment`, with `verbose_json`. With `word`, `srt` and `vtt` have one line per word | |
| `vad` | `true` skips silence and noise, so that a model does not make up words there | `false` |
| `vad_threshold` | 0 to 1. Higher needs clearer speech | 0.5 |
| `diarizer` | `nemotron-3-diarization` says who spoke, for models that list it. Not with `stream` | |
| `stream` | `true` for server-sent events. See [Streaming](#streaming) | `false` |
| `temperature` | 0 to 1, for [Whisper](models/whisper.md) | 0 |
| `beam_size` | Up to 8, for Whisper and [Cohere Transcribe](models/cohere-transcribe.md) | the model's own |
| `control` | JSON object with settings of one model. See its page | |

Models without word times place subtitle lines by the pauses in the recording. These can be off by about a second.

With `vad`, times still count from the start of the recording, pauses under two seconds stay in, and a recording without speech gives an empty text.

To transcribe up to 16 recordings in one request, repeat `file`. The response is `{"transcripts":[{"file":"a.wav","text":"..."}]}` for `json`, or one line per file for `text`.

With speakers, each segment in `json` and `verbose_json` has a `speaker`. Lines of `text`, `srt` and `vtt` start with it.

## POST /v1/audio/translations

Send the same multipart fields to ask for English text. Only [Whisper large-v3-turbo](models/whisper.md#translation) takes this, and it usually answers in the language of the recording.

## Image and video

All three routes take these fields as JSON. See the model guides for size and feature limits. The examples use `jq`.

| Field | Value |
|---|---|
| `model`, `prompt` | Required |
| `size` | `1024x1024`, or `auto` for the model's choice. Or send `width` and `height` |
| `steps` | Number of steps |
| `seed` | 0 or more. `-1` picks one |
| `guidance_scale` | How closely to follow the prompt |
| `negative_prompt` | What to avoid |
| `n` | 1 to 10 images, each with the next seed. Not for video |
| `text_encoder` | One of the model's `text_encoders` |
| `stream` | `true` reports each step |
| `preview` | `true` adds a small PNG to each step, in `preview_b64`. Needs `stream`. From text only, with FLUX, Z-Image, Qwen Image, Wan2.2 and LTX-2.5 |
| `embed_settings` | `false` keeps the prompt and settings out of the PNG |

`effective` in the answer has the settings that were used, with the seed.

With `"stream":true`, the answer is a list of events: one with `step` 0 when the first step starts, one after each step, and the last with the result. Closing the connection stops the work.

```text
data: {"step":3,"steps":16,"type":"image_generation.progress"}
data: {"b64_json":"...","created_at":1797940000,"format":"png","type":"image_generation.completed"}
```

The names start with `image_edit` for edits and `video_generation` for video. An `error` event reports a failure. On NVIDIA cards under WSL2, a video can start again at step 0.

### POST /v1/images/generations

```sh
multimodal pull qwen-image-2.1
curl -fsS http://127.0.0.1:8000/v1/images/generations \
  -H 'Content-Type: application/json' \
  -d '{"model":"qwen-image-2.1","prompt":"A red kite over a grassy field","seed":42}' \
  | jq -r .image_b64 | base64 -d > kite.png
```

Returns a PNG in `image_b64`, and in `data[0].b64_json` for OpenAI clients. With `n`, `data` has every image with its `seed`.

| Field | Value |
|---|---|
| `boxes`, `flow_shift` | For [FLUX.3 Klein](models/flux.md) |
| `sigmas` | Your own noise schedule, for [Qwen Image](models/qwen-image.md), [FLUX.2 Klein](models/flux2.md), [Z-Image](models/z-image.md) |
| `max_sequence_length` | Longest prompt, for FLUX.2 Klein and Z-Image |
| `cfg_normalization`, `cfg_truncation`, `publisher_precision` | For Z-Image |
| `mu`, `std`, `alpha`, `snapback` | For [Ideogram](models/ideogram.md) |
| `min_generation_area`, `pack_weights` | For [MiniMax-H3-Image](models/minimax-h3.md) |
| `output_format`, `output_compression` | `png` and `100`, for OpenAI clients |
| `user`, `quality`, `style`, `background`, `moderation`, `input_fidelity` | Accepted for OpenAI clients, without effect |

### POST /v1/images/edits

```sh
curl -fsS http://127.0.0.1:8000/v1/images/edits \
  -F model=qwen-image-2.1 -F image=@kite.png -F 'prompt=Make the kite blue' \
  | jq -r .image_b64 | base64 -d > blue-kite.png
```

| Field | Value |
|---|---|
| `image` | PNG or JPEG: a file in a form, or base64 in JSON. Up to 10, as `image[]` files or a JSON array, about 18 MiB together |
| Large pictures | A side above 4096 pixels is scaled down to that first. Above 64 megapixels a picture is refused |
| `mask`, `strength` | Repaint a part, for [Z-Image](models/z-image.md#image-to-image-and-inpainting) and [FLUX.2 Klein](models/flux2.md#inpainting) |
| `output_resolution` | Size to which the images are scaled, for [Qwen Image](models/qwen-image.md) |

### POST /v1/clips and /v1/videos

`/v1/videos` is an alias for `/v1/clips`. The response contains an MP4 in `video_b64`.

```bash
multimodal pull wan2.2-ti2v-5b
curl -fsS http://127.0.0.1:8000/v1/clips \
  -H 'Content-Type: application/json' \
  -d '{"model":"wan2.2-ti2v-5b","prompt":"A red paper kite sways in a deep blue sky above a wide grassy field.","seed":42}' \
  | jq -r .video_b64 | base64 -d > kite.mp4
```

| Field | Value |
|---|---|
| `num_frames`, `fps` | Length and frame rate |
| `image` | First frame, as base64 PNG or JPEG |
| `end_image` | Last frame ([LTX-2.5](models/ltx.md)) |
| `audio` | `true` makes sound too (LTX-2.5) |
| `audio_reference`, `audio_start_time` | Base64 WAV to follow, and where to start in it, in seconds (LTX-2.5) |
| `video_reference`, `retake_start_time`, `retake_end_time` | Base64 video, and the part of it to make again, in seconds (LTX-2.5) |
| `retake_video`, `retake_audio`, `retake_keep_source` | What a retake changes (LTX-2.5) |
| `flow_shift`, `sampler`, `strength` | See the page of [Wan2.2](models/wan.md) or LTX-2.5 |
| `task` | Left out, it follows from the inputs |

## Streaming

With a model that supports live output, the server forwards chunks as the model produces them.

```sh
curl -fsSN http://127.0.0.1:8000/v1/audio/speech \
  -H 'Content-Type: application/json' \
  -d '{"model":"kokoro","input":"Hello","response_format":"pcm","stream":true,"stream_format":"sse"}'
```

| To stream | Send | You get |
|---|---|---|
| Speech | `"stream":true` and `"response_format":"pcm"` | Sound in chunks |
| Speech as events | also `"stream_format":"sse"` | `speech.audio.delta` with base64 `audio`, then `speech.audio.done` |
| Speech as NDJSON | `Accept: application/x-ndjson`, with `sample_rate`, `"channels":1`, `"encoding":"pcm_s16le"`, `"stream":true`, `seed` and `settings` | `metadata`, `audio` with base64 PCM, and `final`. Not with a recording to copy |
| A transcript | form field `stream=true` | `transcript.text.delta`, then `transcript.text.done` with the whole text, and `segments` or `words` if you asked for them |
| A transcript with speakers | the same, with a diarization model | `transcript.text.segment` for each turn |

### WebSocket speech and live transcription

Use a WebSocket client and wait for `session.created` before sending input.

**Speech**, `GET /v1/audio/speech/stream`: send one message, then read binary PCM until `speech.done`.

```json
{"type":"speech.create","model":"kokoro","input":"Hello","voice":"af_heart"}
```

[KittenTTS](models/kittentts.md#text-in-pieces) also takes text in pieces. Send `session.config` with the model and voice, `input_text.append` for each `text`, and `input_text.done` at the end. `input_text.commit` speaks what was sent so far.

**Live transcription**, `GET /v1/audio/transcriptions/stream`: send the settings, then the sound as binary messages of mono 32-bit float PCM at 16 kHz.

```json
{"type":"session.config","session":{"model":"whisper-large-v3-turbo","vad":true}}
```

| Setting in `session` | Value | Default |
|---|---|---|
| `model` | A model with `live_microphone` in `multimodal show`, [Moonshine](models/moonshine.md) or [Nemotron 3 Diarization](models/nemotron-diar.md) | |
| `language`, `prompt`, `control`, `timestamp_granularities` | As in a [transcription request](#post-v1audiotranscriptions) | |
| `vad` | `true` finds each turn and returns its text at the pause | `false` |
| `silence_ms` | Pause that ends a turn, 200 to 5000 | 700 |
| `vad_threshold` | 0 to 1 | 0.5 |

| You send | What it does |
|---|---|
| `{"type":"input_audio.done"}` | Ends the sound |
| `{"type":"cancel"}` | Stops the work |

| You get | Meaning |
|---|---|
| `transcript.text.delta` | New words |
| `transcript.text.snapshot` | The text so far, which replaces what came before |
| `transcript.text.done` | The whole text |
| `transcript.text.segment`, `transcript.text.segment.partial` | A finished or running turn of one speaker, from a diarization model |
| `input_audio.speech_started`, `input_audio.speech_stopped` | With `vad`: a turn starts or ends, at `audio_start_ms` or `audio_end_ms` |
| `transcript.text.turn` | With `vad`: the `text` of a turn, with `start` and `end` in seconds |

A session can last for hours. You can send up to 10 minutes of sound ahead of the model.

A model that takes a limited length of audio at once, such as 60 seconds, is given the next part at a quiet moment, and you still get one text. A model that writes only at the end of a part gets parts of up to 20 seconds, or 30 while it is behind, so its words arrive in steps. With [Moonshine](models/moonshine.md) you can send 30 minutes ahead.

For a voice assistant, `input_audio.speech_started` is the moment to stop an answer that is playing. A shorter `silence_ms` answers sooner but splits sentences, and a model then writes less exactly.

### OpenAI Realtime transcription

`GET /v1/realtime` takes clients of the OpenAI Realtime API, for transcription only. This script transcribes a file with the OpenAI SDK.

```sh
# needs ffmpeg and venv, on Ubuntu: sudo apt install ffmpeg python3-venv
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

For a microphone, leave out `turn_detection`. The server then ends each turn at a pause, and the client only reads events.

| You send | What you can set |
|---|---|
| `session.update` | `type`: `transcription`. In `audio.input`: the three rows below. Send it before the sound, or after a commit |
| ... `transcription` | `model`, `language`, `prompt` |
| ... `turn_detection` | `server_vad` with `silence_duration_ms` (200 to 5000, default 500) and `threshold` (0 to 1, default 0.5), or `null` to end turns with a commit |
| ... `format` | `audio/pcm` at 24000 Hz |
| `input_audio_buffer.append` | `audio`: 16-bit mono PCM at 24 kHz in base64, at most 8 MiB |
| `input_audio_buffer.commit` | Ends the turn |
| `input_audio_buffer.clear` | Drops the sound of the turn |

| You get | Meaning |
|---|---|
| `session.created`, `session.updated` | The session is ready |
| `input_audio_buffer.speech_started`, `speech_stopped`, `committed`, `cleared` | State of the turn |
| `conversation.item.input_audio_transcription.delta` | New words, from models that write while they hear |
| `conversation.item.input_audio_transcription.completed` | The whole text of the turn |
| `conversation.item.input_audio_transcription.failed`, `error` | What went wrong |

A delta cannot take a word back, so the text in `completed` is the final one.

`noise_reduction`, `prefix_padding_ms` and `include` are accepted, without effect. Other events, such as `response.create`, get an `unsupported_event` error.
There are no conversation sessions, `semantic_vad`, G.711 audio or log probabilities.

## Errors

HTTP errors have an `error` object with a human-readable `message`, a `hint` for what to do next, and a machine-readable `code`. `runner_unavailable` and `runner_out_of_memory` mean that the model has stopped, and the next request loads it again.

```json
{"error":{"code":"model_not_found","hint":"did you mean kokoro? See: multimodal list --all","message":"no model named 'kokorro'"}}
```

| Status | Meaning |
|---|---|
| 400 | A field is wrong or not known. The message names it |
| 404 | No model with this name |
| 408 | `upload_timeout`: the upload stood still for 60 seconds |
| 409 | The model to delete is loaded or downloading, or a voice with this name exists |
| 413 | Too large. The request body limit is 25 MiB, for speech 9 MiB, for a [recording](#post-v1audiotranscriptions) more |
| 415 | JSON without `Content-Type: application/json` |
| 429 | 512 requests are waiting. Try again after `Retry-After` |
| 503 | The model is not pulled or cannot load, or waited 5 minutes for memory (`memory_busy`) |
