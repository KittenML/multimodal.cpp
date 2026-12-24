# Use it from other apps

Apps that speak the OpenAI API can use `multimodal serve`: give them `http://127.0.0.1:8000/v1` as the address and any text as the API key. Multimodal.cpp does not run chat models, so keep Ollama or llama.cpp for chat.

## Open WebUI

Speech, transcription and pictures, tested with Open WebUI 0.14.3. Pull the models and start the server:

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

Pictures need a GPU; see [FLUX memory](models/flux.md#precision-and-memory). Leave out the last six settings if you don't want them. Name the image model with its precision, as above, when you pulled one other than the default.

### Open WebUI in Docker

Pass the same settings with `-e`.

- Linux: add `--network=host` to `docker run`, and keep the addresses above.
- Docker Desktop (Mac, Windows): use `http://host.docker.internal:8000/v1` in place of `http://127.0.0.1:8000/v1`. This needs Multimodal.cpp 0.1.5 or later. An app that connects this way can use models, but cannot download or delete them or use your saved voices.

## llama-swap

[llama-swap](https://github.com/mostlygeek/llama-swap) puts several servers behind one address and starts each when a request names its model. Tested with v286, after pulling the models. Save this as `config.yaml`, beside your llama.cpp models:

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

## Web pages and browser extensions

A page from another address has to be named when the server starts: see [`--allow-origin`](server.md).
