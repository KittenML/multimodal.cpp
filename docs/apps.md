# Use it from other apps

Apps that speak the OpenAI API can use `multimodal serve`.

| Setting in the app | Value |
| --- | --- |
| Address | `http://127.0.0.1:8000/v1` |
| API key | Any text |

Multimodal.cpp does not run chat models, so keep Ollama or llama.cpp for chat. For coding agents, see [Use it from coding agents](agents.md).

The recipes for SillyTavern, LibreChat, AnythingLLM, n8n and Obsidian use these models. Pull the ones you need, then run `multimodal serve`:

```sh
multimodal pull kokoro
multimodal pull whisper-turbo
multimodal pull flux-3-image-klein:q4_k
```

For an app in Docker, change the address as for [Open WebUI in Docker](#open-webui-in-docker).

## Open WebUI

Open WebUI can use your computer for speech, transcription and pictures. Pull the models and start the server:

```sh
multimodal pull kitten-tts-nano-0.8
multimodal pull kitten-asr-tiny
multimodal pull flux-3-image-klein:q4_k
multimodal serve
```

In another terminal, start Open WebUI with these settings:

```sh
export AUDIO_TTS_ENGINE=openai
export AUDIO_TTS_OPENAI_API_BASE_URL=http://127.0.0.1:8000/v1
export AUDIO_TTS_OPENAI_API_KEY=none
export AUDIO_TTS_MODEL=kitten-tts-nano-0.8
export AUDIO_TTS_VOICE=Bella
export AUDIO_STT_ENGINE=openai
export AUDIO_STT_OPENAI_API_BASE_URL=http://127.0.0.1:8000/v1
export AUDIO_STT_OPENAI_API_KEY=none
export AUDIO_STT_MODEL=kitten-asr-tiny
export ENABLE_IMAGE_GENERATION=true
export IMAGE_GENERATION_ENGINE=openai
export IMAGES_OPENAI_API_BASE_URL=http://127.0.0.1:8000/v1
export IMAGES_OPENAI_API_KEY=none
export IMAGE_GENERATION_MODEL=flux-3-image-klein:q4_k
export IMAGE_SIZE=512x512
open-webui serve
```

In Windows PowerShell, write `$env:NAME="value"` for each `export NAME=value`.

Open WebUI saves them on its first start. After that, change them in its admin panel, under Audio and Images.

- Pictures really want a GPU. On a 4-vCPU machine without one, a 512x512 picture took about 2 minutes. See [FLUX memory](models/flux.md#precision-and-memory).
- Leave out the last six settings if you don't want pictures.

### Open WebUI in Docker

Run `multimodal serve` on your computer as usual; only Open WebUI runs in Docker.

With Docker Desktop on Mac or Windows, this starts Open WebUI with speech. For transcription and pictures too, add their settings before you first run it, as described below.

```sh
docker run -d -p 3000:8080 -v open-webui:/app/backend/data --name open-webui -e AUDIO_TTS_ENGINE=openai -e AUDIO_TTS_OPENAI_API_BASE_URL=http://host.docker.internal:8000/v1 -e AUDIO_TTS_OPENAI_API_KEY=none -e AUDIO_TTS_MODEL=kitten-tts-nano-0.8 -e AUDIO_TTS_VOICE=Bella ghcr.io/open-webui/open-webui:main
```

Then open <http://localhost:3000>. `host.docker.internal` is what your computer is called from inside Docker.

For transcription and pictures, add the settings above with `-e` before the image name, writing `host.docker.internal` wherever they say `127.0.0.1`. For transcription that is:

```
-e AUDIO_STT_ENGINE=openai -e AUDIO_STT_OPENAI_API_BASE_URL=http://host.docker.internal:8000/v1 -e AUDIO_STT_OPENAI_API_KEY=none -e AUDIO_STT_MODEL=kitten-asr-tiny
```

On Linux, change that command like this:

- add `--network=host`,
- leave out `-p 3000:8080`,
- write `127.0.0.1` wherever it says `host.docker.internal`,
- open <http://localhost:8080>.

### Good to know

- Other models work too, such as `kokoro` with the voice `af_heart` for speech, or `moonshine-streaming-tiny` for transcription.
- Open WebUI saves the settings on its first start and ignores them later, even in a new container that keeps the `open-webui` volume.
- After the first start, or if you already run Open WebUI in Docker, enter the addresses and model names in its admin panel instead, under Audio and Images.
- An app that connects this way can use models, but cannot download or delete them or use your saved voices.

## SillyTavern

SillyTavern uses port 8000 itself, so start the server on another port. It names a model without a precision, so for pictures pull the default one:

```sh
multimodal pull flux-3-image-klein
multimodal serve --port 8001
```

In SillyTavern, open Extensions, and turn TTS on.

| Where | Setting | Value |
| --- | --- | --- |
| TTS | Provider | OpenAI Compatible |
| | Provider Endpoint | `http://127.0.0.1:8001/v1/audio/speech` |
| | Model | `kokoro` |
| | Available Voices | `af_heart,am_michael` |
| Image Generation | Source | Custom (OpenAI-compatible) |
| | Endpoint Base URL | `http://127.0.0.1:8001/v1` |
| | Model | `flux-3-image-klein` |

Then give each character a voice in the TTS settings.

## LibreChat

For speech, add this to `librechat.yaml` and restart LibreChat:

```yaml
speech:
  tts:
    openai:
      url: "http://127.0.0.1:8000/v1/audio/speech"
      apiKey: "local"
      model: "kokoro"
      voices: ["af_heart", "am_michael"]
  stt:
    openai:
      url: "http://127.0.0.1:8000/v1/audio/transcriptions"
      apiKey: "local"
      model: "whisper-turbo"
```

Then, in Settings, under Speech, set both engines to External.

For pictures, add this to `.env` and give an agent the OpenAI Image Tools:

```sh
IMAGE_GEN_OAI_API_KEY=local
IMAGE_GEN_OAI_BASEURL=http://127.0.0.1:8000/v1
IMAGE_GEN_OAI_MODEL=flux-3-image-klein:q4_k
```

## AnythingLLM

| Settings page | Setting | Value |
| --- | --- | --- |
| Voice & Speech, speech-to-text | Provider | Generic OpenAI |
| | Base URL | `http://127.0.0.1:8000/v1` |
| | Transcription Model | `whisper-turbo` |
| Voice & Speech, text-to-speech | Provider | OpenAI Compatible |
| | Base URL | `http://127.0.0.1:8000/v1` |
| | TTS Model | `kokoro` |
| | Voice Model | `af_heart` |
| Image Generation | Provider | LocalAI |
| | LocalAI Base URL | `http://127.0.0.1:8000/v1` |
| | API Key | Any text |
| | Model | `flux-3-image-klein:q4_k` |

In a chat, `/img A red kite` makes a picture.

## n8n

In the OpenAI credential, set the API Key to any text and the Base URL to `http://127.0.0.1:8000/v1`. Then use the OpenAI node:

| Action | Model |
| --- | --- |
| Generate audio | TTS-1, which is `kokoro` |
| Transcribe a recording | Nothing to choose: it uses `whisper-turbo` |
| Generate an image | By ID: `flux-3-image-klein:q4_k` |

## Obsidian

The [Whisper plugin](https://github.com/nikdanilov/whisper-obsidian-plugin) turns speech into notes. Start the server so that Obsidian may call it:

```sh
multimodal serve --allow-origin app://obsidian.md
```

Install Whisper from the community plugins, and set:

| Setting | Value |
| --- | --- |
| Whisper API Key | Any text |
| API URL | `http://127.0.0.1:8000/v1/audio/transcriptions` |
| Model | `whisper-1` |

## llama-swap

[llama-swap](https://github.com/mostlygeek/llama-swap) puts several servers behind one address and starts each when a request names its model. Tested with v286 on Linux, after pulling the models. Save this as `config.yaml`, beside your llama.cpp models:

```yaml
models:
  kitten-tts-nano-0.8:
    cmd: multimodal serve --port ${PORT} --models kitten-tts-nano-0.8 --no-ui
  kitten-asr-tiny:
    cmd: multimodal serve --port ${PORT} --models kitten-asr-tiny --no-ui
```

```sh
llama-swap --config config.yaml --listen 127.0.0.1:9292
```

Apps then use `http://127.0.0.1:9292/v1`.

## Web pages

A page from another address has to be named when the server starts: see [`--allow-origin`](server.md#web-pages-and-access).
