# Use it from other apps

Apps that speak the OpenAI API can use `multimodal serve`. Give them `http://127.0.0.1:8000/v1` as the address and any text as the API key. For chat models, keep Ollama or llama.cpp.

## Open WebUI

Use your computer for speech, transcription and pictures. Pull the models and start the server.

```sh
multimodal pull kitten-tts-nano-0.8
multimodal pull kitten-asr-tiny
multimodal pull flux-3-image-klein:q4_k
multimodal serve
```

In another terminal, start Open WebUI with these settings. Leave out the last six if you do not want pictures, which need a GPU to be fast.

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

Open WebUI saves the settings on its first start. After that, change them in its admin panel, under Audio and Images.

### Open WebUI in Docker

Run `multimodal serve` on your computer as usual. With Docker Desktop on Mac or Windows, this starts Open WebUI with speech and transcription at <http://localhost:3000>.

```sh
docker run -d -p 3000:8080 -v open-webui:/app/backend/data --name open-webui -e AUDIO_TTS_ENGINE=openai -e AUDIO_TTS_OPENAI_API_BASE_URL=http://host.docker.internal:8000/v1 -e AUDIO_TTS_OPENAI_API_KEY=none -e AUDIO_TTS_MODEL=kitten-tts-nano-0.8 -e AUDIO_TTS_VOICE=Bella -e AUDIO_STT_ENGINE=openai -e AUDIO_STT_OPENAI_API_BASE_URL=http://host.docker.internal:8000/v1 -e AUDIO_STT_OPENAI_API_KEY=none -e AUDIO_STT_MODEL=kitten-asr-tiny ghcr.io/open-webui/open-webui:main
```

For pictures, add the last six settings above with `-e`, and `host.docker.internal` in place of `127.0.0.1`.

On Linux, use `--network=host` in place of `-p 3000:8080`, write `127.0.0.1` in place of `host.docker.internal`, and open <http://localhost:8080>.

## llama-swap

[llama-swap](https://github.com/mostlygeek/llama-swap) puts several servers behind one address and starts each when a request names its model. Tested with v286 on Linux. Pull the models, then save this as `config.yaml`, beside your llama.cpp models.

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

[LocalAI](https://github.com/mudler/LocalAI) can send recordings to Multimodal.cpp for transcription (tested with 5.3.1 on x86-64 Linux). Start the server.

```sh
multimodal pull whisper-turbo:f16 --device cpu
multimodal serve --device cpu --models whisper-turbo --no-ui
```

Save this as `whisper-turbo-local.yaml` in LocalAI's models directory. Then use the model `whisper-turbo-local` on LocalAI's `/v1/audio/transcriptions`.

```yaml
name: whisper-turbo-local
backend: localai-proxy
known_usecases: [transcript]
proxy:
  upstream_url: http://127.0.0.1:8000
  upstream_model: whisper-turbo:f16
```

For speech, call Multimodal.cpp's `/v1/audio/speech` directly: LocalAI 5.3.1 cannot pass it on.

## Web pages

A page from another address has to be named when the server starts: see [`--allow-origin`](server.md).
