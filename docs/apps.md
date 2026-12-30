# Use it from other apps

Apps that speak the OpenAI API can use `multimodal serve`: give them `http://127.0.0.1:8000/v1` as the address and any text as the API key. Multimodal.cpp does not run chat models, so keep Ollama or llama.cpp for chat.

## Open WebUI

Speech, transcription and pictures, tested with Open WebUI 0.14.3 on Linux with an NVIDIA GPU, and speech and transcription with Docker Desktop on a Mac. Pull the models and start the server:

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

Pictures really want a GPU (on a 4-vCPU machine without one, a 512x512 picture took about 2 minutes); see [FLUX memory](models/flux.md#precision-and-memory). Leave out the last six settings if you don't want them. Name the image model with its precision, as above, when you pulled one other than the default.

### Open WebUI in Docker

Run `multimodal serve` on your computer as usual; only Open WebUI runs in Docker.

With Docker Desktop on Mac or Windows, this starts Open WebUI with speech. For transcription and pictures too, add their settings before you first run it, as described below.

```sh
docker run -d -p 3000:8080 -v open-webui:/app/backend/data --name open-webui -e AUDIO_TTS_ENGINE=openai -e AUDIO_TTS_OPENAI_API_BASE_URL=http://host.docker.internal:8000/v1 -e AUDIO_TTS_OPENAI_API_KEY=none -e AUDIO_TTS_MODEL=kitten-tts-nano-0.8 -e AUDIO_TTS_VOICE=Bella ghcr.io/open-webui/open-webui:main
```

Then open <http://localhost:3000>. `host.docker.internal` is what your computer is called from inside Docker. For transcription and pictures, add the settings above with `-e` before the image name, writing `host.docker.internal` wherever they say `127.0.0.1`. For transcription that is:

```
-e AUDIO_STT_ENGINE=openai -e AUDIO_STT_OPENAI_API_BASE_URL=http://host.docker.internal:8000/v1 -e AUDIO_STT_OPENAI_API_KEY=none -e AUDIO_STT_MODEL=kitten-asr-tiny
```

Other models work too, such as `kokoro` with the voice `af_heart` for speech, or `moonshine-streaming-tiny` for transcription. Open WebUI saves the settings on its first start and ignores them later, even in a new container that keeps the `open-webui` volume. After the first start, or if you already run Open WebUI in Docker, enter the addresses and model names in its admin panel instead, under Audio and Images. An app that connects this way can use models, but cannot download or delete them or use your saved voices.

On Linux, add `--network=host` to that command, leave out `-p 3000:8080`, write `127.0.0.1` wherever it says `host.docker.internal`, and open <http://localhost:8080>.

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

## LocalAI

File transcription through [LocalAI's `localai-proxy` backend](https://github.com/mudler/LocalAI/tree/v5.3.1/backend/go/localai-proxy) passed on Debian 12 x86-64 with LocalAI 5.3.1 and a transparent loopback relay. To connect the backend directly on the same machine, start Multimodal.cpp:

```sh
multimodal pull whisper-turbo:f16 --device cpu
multimodal serve --host 127.0.0.1 --port 8000 --device cpu --models whisper-turbo --no-ui
```

Add `whisper-turbo-local.yaml` to LocalAI's models directory and use `whisper-turbo-local` on LocalAI's `/v1/audio/transcriptions` endpoint.

```yaml
name: whisper-turbo-local
backend: localai-proxy
known_usecases: [transcript]
proxy:
  upstream_url: http://127.0.0.1:8000
  upstream_model: whisper-turbo:f16
```

For speech generation, call Multimodal.cpp's `/v1/audio/speech` directly. LocalAI 5.3.1's proxy sends speech requests to `/tts`, which returns 404 on Multimodal.cpp.

## Web pages

A page from another address has to be named when the server starts: see [`--allow-origin`](server.md).
