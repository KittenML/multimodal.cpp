# HTTP API

`multimodal serve` runs your models behind an OpenAI-compatible HTTP API.

- First [install Multimodal.cpp](install.md).
- To connect an app such as Open WebUI, see [Use it from other apps](apps.md).

## Start the server

Pull a model and start the server.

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

Open that address in a browser to use the [local page](ui.md).

- It downloads and deletes models, and makes speech, pictures and videos.
- It turns recordings, videos or your microphone into text.
- It works offline, and shows the command and API request behind each result.
- It keeps the last 500 results in that browser, and favourites until you delete them.
- A text becomes one recording with several voices when two or more lines start with the name of a voice, like `Bella: Hello.`
- Where the model can, speech plays while it is made and a transcript shows its words as they come. You can turn either off on the page.
- It is served only on a loopback address. Turn it off with `--no-ui`.

On the same computer, [`multimodal run`](cli.md#manage-models) uses a running server instead of loading the model again.

## Server options

| Option | Use |
| --- | --- |
| `--host`, `--port` | The address. The default is `127.0.0.1:8000`. |
| `--models kokoro,whisper-large-v3-turbo` | The models to serve |
| `--device`, `--offload`, `--threads` | Configure inference |
| `--keep-alive` | How long a model stays loaded after its last request. The default is `5m`. `--keep-alive 0` unloads it as soon as it goes idle. |
| `--max-memory` | The memory that loaded models may use. See [Memory and queueing](#memory-and-queueing). |
| `--set key=value` | A setting that is read when a model loads, such as `lanes=8`, for every served model that has it. A request that loads the model with its own value wins. |
| `--allow-origin` | Let a web page on another address call the API |
| `--no-ui` | Serve only the API |

For authenticated remote access, use a reverse proxy.

## Web pages and access

On a loopback bind:

- Send a loopback `Host` header or the bind address.
- An `Origin` header, if the request has one, must be a loopback HTTP or HTTPS origin, or one named with `--allow-origin`.
- A web page served from such an origin, such as a local app on `http://localhost:3000`, can call the API from the browser.
- An app in a Docker Desktop container can call the server as `host.docker.internal`, with the same limits as a named origin below.

To let a browser extension or a web app on another address use the models, name its origin exactly, once for each:

```sh
multimodal serve --allow-origin chrome-extension://EXTENSION_ID
```

- Whatever that page runs uses your computer, so name only ones you trust.
- It cannot download, delete, unload or manage anything, or see or use your saved voices.
- `--allow-origin` was tried with a browser extension in Chromium on Linux.

JSON routes require `Content-Type: application/json`.

## Memory and queueing

A model loads on its first request. That answer has a `Server-Timing: load;dur=` header with the milliseconds that loading took.

`--max-memory` defaults to `24GB`, or to this computer's memory when that is less. That memory is:

| Computer | Memory |
| --- | --- |
| With NVIDIA or AMD GPUs | The larger of main memory and the memory of all the GPUs it can use |
| Mac | What its GPU can use: two thirds of 8 to 32 GB |

- Each model counts as its estimate (the size of its files if missing, at least `1GB`) plus `0.5GB` per runner.
- A model that fills the free GPU memory may take more than its estimate. Its page says whether a `--max-memory` that you give limits that.
- When space is needed, the least recently used idle model unloads first.
- If a runner runs out of memory during startup, or exits during startup with idle runners present, the server unloads all idle runners and retries once.
- A runner that runs out of memory during a request is not kept. The next request unloads the idle ones and starts it again.

Requests wait in FIFO order for their model and precision until served or disconnected. When 512 requests are already waiting server-wide, the answer is HTTP 429 with `Retry-After: 1`.

Models that do not fit under `--max-memory` together take turns:

- A request for a model that has no room waits until the models at work have finished their requests. New requests for those wait behind it.
- A model that had to load for its turn takes new requests for at least as long as loading took, unless it has nothing to do for 0.25 seconds.
- Models that fit are not held up.
- A request that has waited 5 minutes for memory gets HTTP 503 with the code `memory_busy` and `Retry-After: 1`.
- A live WebSocket session keeps its model until it ends.

Raise `--max-memory` to keep more models loaded if your device has the memory.

## Choose the hardware

On the page, **Run on** (in a model's settings and on the Models screen) offers Automatic, each graphics card and the processor. It offers only what this installation can run that model on. A program names the same in `device`, such as `cpu`, `cuda:1`, `rocm:0` or `metal`:

```sh
curl -fsS http://127.0.0.1:8000/v1/audio/speech -H 'Content-Type: application/json' \
  -d '{"model":"kokoro","input":"Hello","device":"cpu","response_format":"wav"}' -o hello.wav
```

- `device` is a field of a JSON body or a form.
- For a WebSocket, put it in the first message with the model, or in the URL. When the URL has `?model=`, `device` has to be in the URL too.
- Without it, or with `auto`, the server chooses as it did before. One request's choice does not change the next one's.
- A server started with `--device` keeps to it: that device is the only one offered, and a request that names another is refused.

The server keeps one copy of a model per device:

- Each copy counts against `--max-memory`, which is one total for all devices.
- So the first request on other hardware loads the model again.
- The copy that was there stays loaded until `--keep-alive` ends, the memory is needed, or you unload it.
- Another device can have another default precision, which needs its own download.

To use less graphics memory, add `"offload":"8GB"` to an image or video request:

- What does not fit waits in main memory, which is slower.
- Sizes are rounded down to whole GB.
- A change loads the model again.
- `offload` in `GET /v1/models` is a size that helps, for the models that have one.
- A request cannot use more than the server's own [`--offload`](cli.md) and `--max-memory`.

To set the number of CPU threads, add `"threads":8` to a request:

- It is what `--threads` sets on the command line, for the model of this request.
- A change loads the model again once it is idle. Requests without the field keep the server's own count.
- On the page, **Settings** has **Processor threads** for what you start in that browser.
- It is accepted only on a server that is not open to the network.

With `CUDA_VISIBLE_DEVICES` set, only the NVIDIA cards that it lists are offered. Radeon cards are not offered by name while it, `HIP_VISIBLE_DEVICES`, `ROCR_VISIBLE_DEVICES` or `GPU_DEVICE_ORDINAL` is set.

## Health and models

Check that the server is up.

```sh
curl -fsS http://127.0.0.1:8000/health
```

```json
{"status":"ok"}
```

Ask what it has.

```sh
curl -fsS http://127.0.0.1:8000/v1/models
curl -fsS http://127.0.0.1:8000/v1/models/kokoro
curl -fsS http://127.0.0.1:8000/v1/system
curl -fsS 'http://127.0.0.1:8000/v1/audio/voices?model=kokoro'
```

| Route | Returns |
| --- | --- |
| `GET /v1/models` | The catalog, with what is downloaded |
| `GET /v1/models/{id}` | A model's supported tasks, inputs, parameters, output formats and precisions |
| `GET /v1/models/loaded` | The models the server holds |
| `POST /v1/models/unload` | Unloads idle models |
| `GET /v1/audio/voices` | Preset and saved voices |
| `GET /v1/audio/models` | Speech models, for Open WebUI |
| `GET /v1/system` | The computer |
| `GET /v1/requests` | Recent requests |

For inference requests, use `model:precision` to select a precision. Or pass the model ID on its own to use the one shown as `precision`. Pull a precision before requesting it.

### Loaded models

Each entry of `GET /v1/models/loaded` has:

| Field | Meaning |
| --- | --- |
| `id` | `model:precision` |
| `device` | The device that this copy is on |
| `memory_gb` | Memory as counted against `--max-memory` |
| `ram_gb` | The main memory its process uses now. Left out while unknown, such as during a load. |
| `state` | `loading`, `idle`, `busy`, `unloading` or `exited` |
| `offload` | Given if a request set it |
| `threads` | Given if a request set it |
| `expires_in` | Seconds left, when idle |

`POST /v1/models/unload` takes `{"model":"kokoro"}` or `{"model":"kokoro:f32"}`.

- It unloads the idle ones and answers `{"unloaded":["kokoro:f32"],"busy":[]}`.
- A busy model stays loaded and is named in `busy`.
- Add `"device"`, named as in a request that runs the model, to unload only the copy on that hardware.
- `multimodal ps` and `multimodal stop` call these two routes.

### Model list

`GET /v1/models` lists each model's `kind` and `tasks`. It marks downloaded models with `pulled` and `pulled_precisions`. With `?device=cpu` it shows every model as that device sees it.

| Field | Meaning |
| --- | --- |
| `generates_audio` | On video models, true for those that make sound |
| `changes_video` | True where the model can change a part of a video |
| `default_precision` | The model's default on this device |
| `precision` | The one a request gets when it names none: the default, or if it is not downloaded, the largest downloaded one that is smaller and runs on the device |
| `device` | Where the model runs when a request names [no hardware](#choose-the-hardware): `cpu`, `cuda:0`, `rocm:0` or `metal` |
| `devices` | What a request can name for this model |
| `offload` | A size that helps, for the models that have one (see [less graphics memory](#choose-the-hardware)) |
| `text_encoder` | The text encoder that an image model loads when a request names none |
| `text_encoders` | The sizes below for each text encoder it can load, with `pulled` |
| `extras` | For a model with files that only some settings need: one entry each, with `param`, `value` (one, or a list of them) and `missing_bytes` (0 once downloaded). A precision has its own `extras` for files in its own format |
| `precisions` | One entry for each precision, below |

Each entry in `precisions` has:

| Field | Meaning |
| --- | --- |
| `id` | The precision |
| `available` | Whether it runs on this device |
| `missing_runner` | The device could run it, but the installed package lacks the engine |
| `device` | Its own device, when the server runs it somewhere else than the model's `device` |
| `download_bytes`, `missing_bytes` | The download size, and the part that is not on this computer yet |
| `needs_conversion`, `prepared` | Given instead of the sizes. `prepared` is true once it is converted for this device. |
| `partial_bytes` | A download of it is running or stopped part-way: the bytes of it on disk that no downloaded model uses |
| `memory_gb` | Memory, when known |
| `minimum_memory_gb` | For a model that also runs in less |

`DELETE /v1/models/{id}` removes those partial bytes, but keeps a file that another stopped download also has.

### Voices and speech models

`GET /v1/audio/voices` lists preset voices as `{"voices":[{"id":"af_heart","name":"af_heart"}]}`.

- Use `?model=` for one model. Without it, you get every downloaded speech model.
- Pass `?model=` when more than one speech model is downloaded, since a voice belongs to its model.
- Voices you saved are listed with `"saved":true` for models that copy a voice.

`GET /v1/audio/models` lists speech models as `{"models":[{"id":"kokoro"}]}`. It respects `--models` and includes models that have not been downloaded yet.

### System

`GET /v1/models/{id}/threads` answers `{"max":16,"default":8}`: the most a request can name, and what the model takes without it. It follows the same access rule.

`GET /v1/system` describes the computer in GB, so that a client can tell what fits. What cannot be read is left out. The route follows the access rule of the [download routes](#download-and-delete-models).

| Field | Meaning |
| --- | --- |
| `device` | The one that the server started with |
| `devices` | All that a request can name |
| `virtual_gpu` | There in a macOS virtual machine whose GPU cannot run the models. They run on the CPU, and `metal` is refused. |
| `gpu_note` | There when a GPU here is not used, with the reason |
| `version` | The server's version |
| `repository` | The address of its source and documentation |
| `max_memory_gb` | What loaded models may take together (`--max-memory`). One that needs more runs alone. |
| `memory_gb` | There for graphics cards with their own memory, and for the GPU of a Mac, which can use that much of the main memory |
| `offload` | There when the server was started with `--offload` |
| `max_threads` | The most CPU threads a request can name in `threads` |
| `threads` | There when the server was started with `--threads` |
| `cloud` | The address set in `MULTIMODAL_CLOUD_URL` |
| `waitlist` | The address that the page's [Cloud invite form](ui.md#kittenml-cloud) sends to. `MULTIMODAL_CLOUD_WAITLIST=0` turns the form off. |

```json
{"device":{"id":"cuda:0","memory_gb":25.76,"name":"NVIDIA GeForce RTX 4090"},"devices":[{"id":"cuda:0","memory_gb":25.76,"name":"NVIDIA GeForce RTX 4090"},{"id":"cpu","name":"AMD Ryzen 9 7950X 16-Core Processor"}],"disk_free_gb":812.4,"max_memory_gb":24.0,"models_gb":41.02,"ram_gb":67.19,"repository":"https://github.com/KittenML/multimodal.cpp","version":"0.1.7"}
```

### Recent requests

`GET /v1/requests` lists the last 100 requests that used a model or were refused, newest first. It follows the access rule of the [download routes](#download-and-delete-models).

- Each has when it started, its route, model, status, time in milliseconds, and the error if there was one.
- `loaded` is true when the model had to load first.
- An answer that broke off after it began keeps status 200 and has an `error` and a `code`, with a `hint` when memory ran out.
- Texts, sounds and pictures are not kept.

```json
{"data":[{"loaded":false,"method":"POST","model":"kokoro:f32","ms":412.7,"path":"/v1/audio/speech","status":200,"time":1798000000000}],"object":"list"}
```

### Download and delete models

```sh
curl -fsS http://127.0.0.1:8000/v1/models/pull -H 'Content-Type: application/json' -d '{"model":"kokoro:f32"}'
curl -fsSN http://127.0.0.1:8000/v1/events
curl -fsS -X DELETE http://127.0.0.1:8000/v1/models/kokoro:f32
```

| Route | What it does |
| --- | --- |
| `POST /v1/models/pull` | Starts a download, or joins one that is already running, and answers at once. With `"extras": {"language": "de"}`, also the files that these settings need; with `"extras": true`, all of them |
| `POST /v1/models/pull/cancel` | With the same body, stops one and keeps the part already downloaded, so the next pull resumes |
| `GET /v1/events` | Streams changes as server-sent events |
| `DELETE /v1/models/{model:precision}` | Deletes the weights like `multimodal rm`. A model that is loaded or downloading is refused with HTTP 409. |

These four routes work only while the server listens on a loopback address. They refuse web pages from any other address, including another local port.

Downloads keep going when the client disconnects and run one after another.

The events start with the loaded models and the current state of every download:

```text
data: {"models":[{"id":"kokoro:f32","memory_gb":1.8,"object":"model","ram_gb":0.9,"state":"idle"}],"type":"loaded"}
data: {"attempt":1,"done":116391936,"model":"kokoro:f32","state":"downloading","total":365758240,"type":"pull"}
```

A `pull` event has:

| Field | Meaning |
| --- | --- |
| `state` | `queued`, `downloading`, `cancelling`, `cancelled`, `done` or `failed` |
| `error` | On a failed download, with a `message` and a `hint` |
| `retrying` | `true` while there is no connection and the download is tried again |
| `done`, `total` | Bytes. `total` is 0 when unknown. |
| `attempt` | Goes up each time the download is queued again |

The server that a model run leaves open for its page first sends `{"type":"temporary"}`: it ends five minutes after its page is closed.

### Save a voice

For models that copy a voice, save the recording once and then use its name as `voice`.

```sh
curl -fsS http://127.0.0.1:8000/v1/audio/voices \
  -F name=anna -F audio_sample=@anna.mp3 -F 'text=The words Anna says in the recording.'
curl -fsS http://127.0.0.1:8000/v1/audio/speech -H 'Content-Type: application/json' \
  -d '{"model":"qwen3-tts-base","input":"Hello","voice":"anna","response_format":"wav"}' -o hello.wav
```

- Use 5 to 30 seconds of one person, and at most 60.
- `text` is optional, but most models copy better with it and some need it.
- `GET /v1/audio/voices/anna` returns its `text`.
- `GET /v1/audio/voices/anna/audio` returns the recording.
- `DELETE /v1/audio/voices/anna` deletes the voice.

These four routes follow the same access rule as downloads. With a network `--host`, saved voices are not listed and cannot be used. The [command line](cli.md#saved-voices) uses the same voices.

## POST /v1/generate

This endpoint takes these fields.

| Field | Contents |
| --- | --- |
| `model` | The model |
| `task` | The task |
| `prompt` | The text prompt |
| `inputs` | Inputs by role, such as images or audio, as base64 strings or public URLs |
| `params` | Parameters by name |

- Check `/v1/models/{id}` for accepted tasks, input roles and parameters.
- For speech and transcripts, a parameter left out gets the default listed there.
- A parameter also goes by the name of its field on the model-specific route, such as `num_frames` for `frames`.
- The response matches the model-specific route below.

```sh
curl -fsS http://127.0.0.1:8000/v1/generate \
  -H 'Content-Type: application/json' \
  -d '{"model":"kokoro","task":"tts","prompt":"Hello","params":{"response_format":"wav"}}' \
  -o hello.wav
```

## POST /v1/audio/speech

Send JSON with `model` and `input`.
`input` can hold 50,000 characters, and `--max-input-chars` changes that.

| Optional field | Notes |
| --- | --- |
| `voice`, `language`, `speed`, `seed`, `stream` | |
| `control` | A model-specific object |
| `temperature`, `top_p`, `top_k`, `max_tokens`, `cfg_scale` | Sampler fields, on supported models |
| `reference_audio_b64`, `reference_text` | For cloning on supported models, at the top level. `reference_text` when required. |
| `response_format` | `wav`, `pcm`, `mp3` (default), `opus`, `aac` or `flac` |

```sh
curl -fsS http://127.0.0.1:8000/v1/audio/speech \
  -H 'Content-Type: application/json' \
  -d '{"model":"kokoro","input":"Hello","voice":"af_heart","response_format":"wav"}' \
  -o hello.wav
```

- The release includes FFmpeg for formats the model cannot encode directly. A build from source uses the FFmpeg on `PATH`.
- The speech body limit is 9 MiB.
- The overall request body limit is 25 MiB, except for [recordings](#post-v1audiotranscriptions).

### Sample rate of `pcm`

`pcm` is mono 16-bit audio at the model's own rate, and the response does not name the rate. OpenAI's clients assume 24,000 Hz.

| Model | Rate |
| --- | --- |
| `sano` | 22,050 Hz |
| `drama`, `zonos3-mini` | 44,100 Hz |
| `vieneu-v3-turbo` | 48,000 Hz |
| Other speech models | 24,000 Hz |

- `GET /v1/models/{id}` gives it as `outputs.sample_rate`, and `multimodal show <model>` prints it.
- A `wav` response carries its rate. Ask for `wav` when your client cannot be told the rate of `pcm`.

### Pauses and voices in the text

`[pause:1.5s]` or `[pause:500ms]` in `input` leaves that much silence.

- It is on top of the pause that the model makes at the end of a sentence.
- The model speaks the text before and after it as two texts, and between them it can answer other requests that wait.
- A pause can be at most 60 seconds long, and all pauses of a text at most 10 minutes.
- It works for every speech model on this route, not over WebSocket.

`[voice:am_michael]` in `input` changes the voice for the words after it, up to the next such mark.

- `voice` reads what comes before the first one.
- It works on this route for every model with voices of its own.
- An unknown voice gets a 400 before any sound is made.
- Saved voices cannot be named this way.
- OpenAI's voice names, such as `alloy`, are accepted: a model without that voice uses its default one.

## POST /v1/audio/transcriptions

Send multipart `file` and `model`.

| Optional field | Notes |
| --- | --- |
| `language`, `prompt`, `stream` | |
| `temperature` | 0 to 1 |
| `control` | A model-specific JSON object |
| `response_format` | `json` (default), `text`, `verbose_json`, `srt`, `vtt`, and `rttm` for who speaks when |
| `timestamp_granularities[]` | With `verbose_json`, request supported word or segment timestamps |
| `diarizer` | `nemotron-3-diarization` or `pyannote-community-1` adds who spoke |
| `vad`, `vad_threshold` | Keep only the parts with speech |

Limits:

- A recording can be up to 4 hours long and 256 MiB large, or 25 MiB when the server listens on a network address.
- The bundled FFmpeg decodes compressed audio.

To transcribe up to 16 recordings in one request, repeat `file`. The response lists one transcript per file in upload order:

- `json`: `{"transcripts":[{"file":"a.wav","text":"..."}]}`
- `text`: one line per file
- Other formats, `stream` and timestamps take one file.

### Subtitles

- `srt` and `vtt` have lines of one or two rows that fit on a screen.
- Most models time only whole sentences or longer passages. A line inside one is timed by the pauses in the recording and the length of its text, and can be off by about a second.
- With word timestamps, `srt` and `vtt` have one cue per word if the model returns word times.

### Speakers

`diarizer=nemotron-3-diarization` works with models whose settings list it, and so does `diarizer=pyannote-community-1`.

| Format | What it carries |
| --- | --- |
| `json`, `verbose_json` | `speaker` in each of `segments` |
| `text` | A line per turn |
| `srt`, `vtt` | Each cue starts with the speaker |
| `rttm` | A line for each of `segments` |

It needs a whole recording, so no `stream`. The server's platform must be one the diarization model runs on.

A model that reports who spoke returns one segment per speaker turn with a `speaker` field.

- With `stream=true` it sends each turn as a `transcript.text.segment` event instead of text deltas. pyannote Community-1 has no `stream`.
- If its `control` asks for frame probabilities, they come in a top-level `frame_probabilities` field of `verbose_json`, or of the stream's final event.

### Silence and noise

`vad=true` finds the parts of the recording with speech and gives the model only those, so that it makes up fewer words for silence and noise.

- It works with every speech recognition model.
- Times still count from the start of the recording. One without speech gets an empty text.
- Pauses of less than two seconds stay in.
- `vad_threshold` sets the speech threshold from 0 to 1 (default 0.5).
- Models that take live audio can also use it [turn by turn](#websocket-speech-and-live-transcription).
- WeSpeaker keeps its own detector settings.

## POST /v1/audio/translations

Send the same multipart fields to translate speech into English with a model that supports translation.

## POST /v1/audio/alignments

Send `file`, `model` and `text`, the words that are said in the recording, to get the start and end of each word. `language` and `response_format` work as in a transcription. The `json` answer is `{"text":"...","words":[{"word":"And","start":0.32,"end":0.56}]}`. Use [Qwen3-ForcedAligner](models/qwen3-forced-aligner.md) or [Cohere Transcribe](models/cohere-transcribe.md#forced-alignment).

## Music

### POST /v1/audio/music

```sh
curl -fsS http://127.0.0.1:8000/v1/audio/music -H 'Content-Type: application/json' \
  -d '{"model":"ace-step","prompt":"A calm piano ballad","duration":30}' | jq -er .audio_b64 | base64 -d > song.wav
```

Takes a JSON `prompt` and `model`, and the model's settings such as `lyrics`, `duration` and `seed` ([ACE-Step](models/ace-step.md#settings)). Returns a WAV in `audio_b64` and the settings used in `effective`. `seed:-1` picks a random seed. A field the model does not use gets a 400 that names it. `stream:true` follows the steps as server-sent events, with the WAV in the `music_generation.completed` event.

## Image and video

All three routes take a JSON `prompt` and `model`.

| Optional field | Notes |
| --- | --- |
| `size`, or `width` and `height` | `size` is `WIDTHxHEIGHT` |
| `steps`, `seed`, `guidance_scale`, `negative_prompt` | |
| `response_format` | `b64_json` |
| `n` | Image routes make 1 to 10 images. A video request makes one. |

See the model guides for the settings of each model and their limits.

- `seed:-1` picks a random seed.
- The `effective` object of the response lists the settings that were used, with the seed.
- Image replies and completed events report the runner's device in `device`.
- With `n`, each image gets the next seed. `data` lists every image as `b64_json` with its `seed`, and `image_b64` is the first.
- To make one of them again, send its `seed` without `n`.
- A field that the route does not use gets a 400 that names it and lists the accepted ones.

A PNG from the image routes keeps the model, prompt and settings inside, as JSON in an `iTXt` text chunk named `multimodal`. Send `embed_settings:false` to leave them out. Videos do not keep them.

### Follow the steps

Add `stream:true`. The answer is then a list of server-sent events:

1. One with `step` 0 when the prompt has been read and the first step starts.
2. One after each step. The steps count over all the images. Video steps shorter than 0.1 s can share one event.
3. One with the result in `b64_json`, or one for each image of `n`, with its `seed`.

```text
data: {"step":3,"steps":16,"type":"image_generation.progress"}
data: {"b64_json":"...","created_at":1797940000,"format":"png","type":"image_generation.completed"}
```

- The names start with `image_edit` for edits and `video_generation` for clips.
- A request that fails before its first step gets an HTTP error. One that fails later ends with an `error` event.
- On NVIDIA cards under WSL2 `step` can start again at 0. That means the first run got stuck beside another program, and [the clip is made again](models/ltx.md).
- Closing the connection stops the work.

### POST /v1/images/generations

Returns a PNG in `image_b64`, repeated as `data[0].b64_json` for OpenAI clients.

- Some models accept `boxes`, `flow_shift`, `sigmas` or `prompt_upsampling`.
- `size:"auto"` leaves the size to the model.
- For OpenAI clients, both image routes take `output_format:"png"` and `output_compression:100`.
- They ignore `user`, `quality`, `style`, `background`, `moderation` and `input_fidelity`.

### POST /v1/images/edits

Send `image` as a base64 PNG or JPEG, or as an ordered array of up to 10 of them.

- OpenAI clients can upload `multipart/form-data` instead, with one `image` file or several `image[]` files.
- JPEG EXIF orientation is applied.
- A request holds about 18 MiB of images, uploaded or as base64.
- An image can have up to 64 megapixels. One with a side over 4096 pixels is scaled down to that first.
- Models with inpainting ([Z-Image](models/z-image.md#image-to-image-and-inpainting), [FLUX.2 Klein](models/flux2.md#inpainting)) also take `mask` and `strength`. The others refuse a mask.
- Some models accept `output_resolution`.

### POST /v1/clips and /v1/videos

`/v1/videos` is an alias for `/v1/clips`. The response contains an MP4 in `video_b64`.

| Field | Use |
| --- | --- |
| `num_frames`, `fps` | Clip length |
| `image` | First-frame guide, base64 PNG or JPEG |
| `end_image` | Guides the last frame, where supported. Base64 PNG or JPEG. |
| `audio_reference` | A base64 WAV, where supported, with optional `audio_start_time` in seconds |
| `video_reference` | A base64 video to redo part of, with `retake_start_time` and `retake_end_time` in seconds ([LTX](models/ltx.md)) |
| `audio` | Set to true for generated audio, where supported |

The server infers `task` from the references. See the model guides for the references and settings each model accepts.

## Streaming

With a model that supports live output, the server forwards chunks as the model produces them.

| Task | Request | You get |
| --- | --- | --- |
| Speech | `stream:true`, `response_format:"pcm"` | Chunked audio |
| Speech | Also `stream_format:"sse"` | Server-sent events with audio deltas and a done event |
| Uploaded transcription | Multipart field `stream=true` | Server-sent events |

With `timestamp_granularities[]`, the final `transcript.text.done` event also has `segments`, and `words` if you asked for words.

```sh
curl -fsSN http://127.0.0.1:8000/v1/audio/speech \
  -H 'Content-Type: application/json' \
  -d '{"model":"kokoro","input":"Hello","response_format":"pcm","stream":true,"stream_format":"sse"}'
```

For speech models that support NDJSON, send `Accept: application/x-ndjson` and include:

- the native `sample_rate`,
- `channels:1`, `encoding:"pcm_s16le"` and `stream:true`,
- an integer `seed` and a `settings` object.

The response contains `metadata`, base64 PCM in `audio` events and a `final` object. Use regular JSON for cloning.

### WebSocket speech and live transcription

Use a WebSocket client and wait for `session.created` before sending input.

#### Speech socket

`GET /v1/audio/speech/stream`

- For a complete input, send `{"type":"speech.create","model":"kokoro","input":"Hello","voice":"af_heart"}`.
- For text in pieces, use a model whose guide lists it, such as [KittenTTS](models/kittentts.md#text-in-pieces). Send `session.config` with the model and voice, then `input_text.append` with each `text` fragment.
- Send `input_text.commit` to commit buffered text and `input_text.done` to end input.
- The server sends binary audio and a `speech.done` event.

#### Transcription socket

`GET /v1/audio/transcriptions/stream`. Use a model whose guide lists live audio to get text while you speak.

1. Send `{"type":"session.config","session":{"model":"MODEL"}}` with its ID. The session also accepts `language`, `prompt`, a model-specific `control` object and supported `timestamp_granularities` as an array.
2. Send binary mono float32 little-endian PCM at 16 kHz.
3. Send `{"type":"input_audio.done"}`.

| Event you read | Meaning |
| --- | --- |
| `transcript.text.delta` | New text |
| `transcript.text.snapshot` | Replacement text |
| `transcript.text.done` | The final text |
| `transcript.text.segment` | A speaker turn ended, from a model that reports who spoke |
| `transcript.text.segment.partial` | The turn so far, while someone is still talking |
| `transcript.text.progress` | Up to which moment, `audio_end_ms`, all turns are known |

If a session with a speech model asks for times, it also gets each finished segment as `transcript.text.segment`.

Send `{"type":"cancel"}` or close the socket to cancel.

If others use the model, your session may have to wait. The server then sends `session.waiting` at once, and `session.updated` when your session goes on. You can send audio meanwhile.

A live transcription can go on for hours.

- If the model takes a limited length of audio at once, such as 60 seconds, the server moves on to the next part at a quiet moment and returns one text.
- A model that writes only at the end of a part gets parts of at most 20 seconds, so its words appear sooner, or 30 seconds while it is behind the speaker.
- You can send audio faster than it was spoken, up to 10 minutes ahead of the model, or 30 minutes with [Moonshine](models/moonshine.md).

#### Speaker names

To see who says what, add `"diarizer":"nemotron-3-diarization"` to the session. This needs an NVIDIA or AMD graphics card and a model for which `multimodal show` lists `live_speakers`.

- Each finished segment comes as `transcript.text.segment`, with `start`, `end`, `text` and `speaker`.
- `transcript.text.done` has all of them in `segments`. Request `"timestamp_granularities":["word"]` to get timed words with speaker labels where known, in the segment events and the final `words` array.
- In the Playground, select **Speaker labels** and **Times for every → Word** to use the speakers of completed words in the live draft. The saved transcript still uses the whole recording.
- If the diarization model cannot run, for example because the card has too little free memory, the server sends `speakers.unavailable` with an `error`, and the words go on without speakers.

#### Voice assistants

Add `"vad":true` to the session. The server then finds the turns in the audio, and the model hears nothing in between, so it makes up fewer words for silence and noise.

| Setting | Value |
| --- | --- |
| `silence_ms` | The pause that ends a turn, from 200 to 5000. Without it, 0.7 seconds. |
| `vad_threshold` | The speech threshold |

A turn's text comes right away. The session gets three more events, with times from the start of the session:

```text
{"type":"input_audio.speech_started","audio_start_ms":2608}
{"type":"input_audio.speech_stopped","audio_end_ms":5456}
{"type":"transcript.text.turn","start":2.608,"end":5.456,"text":"What is the weather like today?"}
```

`input_audio.speech_started` is the moment to stop an answer that is playing. A short pause makes answers faster but splits sentences, and a model writes less exactly when it hears only a part of a sentence.

### OpenAI Realtime transcription

`GET /v1/realtime` is an OpenAI Realtime API transcription session. A client written for it, such as the OpenAI SDK, only needs another address and a model with live audio.

To try it with a recording `speech.wav`:

1. Start `multimodal serve`.
2. Save the script below as `transcribe.py`.
3. Run these commands. They need `ffmpeg`, and on Ubuntu `python3-venv` (`sudo apt install ffmpeg python3-venv`).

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

Turn detection:

- `"turn_detection": null` means that the client ends each turn with a commit.
- Leave it out for server VAD, the default. The server ends a turn at a pause and sends its text, so a client that streams a microphone only reads events.
- A new `turn_detection` object resets any omitted threshold and silence duration to their defaults.

The server takes these events:

| Event | What you can set |
|---|---|
| `session.update` | `session.type` `"transcription"`. In `audio.input`: `transcription` with `model`, `language` and `prompt`; `turn_detection` `server_vad` with `silence_duration_ms` from 200 to 5000 (default 500) and `threshold` from 0 to 1 (default 0.5), or `null`; `format` `audio/pcm` at 24000 Hz. Send it before audio, or after a commit. |
| `input_audio_buffer.append` | `audio`: 16-bit mono PCM at 24 kHz in base64, at most 8 MiB in one event |
| `input_audio_buffer.commit` | ends the turn |
| `input_audio_buffer.clear` | drops the audio of the turn |

It sends:

- `session.created`, `session.updated`
- `input_audio_buffer.speech_started`, `speech_stopped`, `committed` and `cleared`
- `conversation.item.input_audio_transcription.delta`, `completed` and `failed`
- `error`

A model that writes while it hears sends `delta` events during the turn. Other models send the text when the turn ends. A delta cannot take a word back, so if a model changes one, the transcript in `completed` is the right one.

Not supported:

- Any other event, such as `response.create`, gets an `error` with the code `unsupported_event`, and the session goes on.
- There are no conversation sessions, `semantic_vad`, G.711 audio or log probabilities.
- `noise_reduction`, `prefix_padding_ms` and `include` are accepted and change nothing.

## Errors

HTTP errors have an `error` object with a human-readable `message`, a `hint` for what to do next, and a machine-readable `code`.

| Status | When |
| --- | --- |
| 400 | Invalid requests |
| 404 | Unknown model IDs |
| 408 | An upload stands still for 60 seconds. Code `upload_timeout`. |
| 409 | A conflict, such as deleting a model that is loaded or downloading, or saving a voice under a name that exists |
| 429 | 512 requests are already waiting |
| 503 | A model needs to be pulled or cannot load, or `memory_busy` |

`runner_unavailable` and `runner_out_of_memory` say that the model has stopped. The next request loads it again.

```sh
curl -sS -w '\nHTTP %{http_code}\n' http://127.0.0.1:8000/v1/models/unknown
```

```text
{"error":{"code":"model_not_found","hint":"see: multimodal list --all","message":"no model named 'unknown'"}}
HTTP 404
```
