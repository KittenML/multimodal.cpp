# Use it with Home Assistant

Speak to [Home Assistant](https://www.home-assistant.io/) in English and hear it answer, with speech and transcription running on your own computer. [wyoming_openai](https://github.com/roryeckel/wyoming_openai) connects the two.

You need a Linux computer with Docker on the same network as Home Assistant. It need not be the one that runs Home Assistant. The two models are about 1 GB to download.

## Start Multimodal.cpp

```sh
curl -fsSL https://raw.githubusercontent.com/KittenML/multimodal.cpp/main/install.sh | sh
export PATH="${MULTIMODAL_PREFIX:-$HOME/.local}/bin:$PATH"
multimodal pull kitten-asr-tiny
multimodal pull kitten-tts-nano-0.8
multimodal serve --keep-alive 24h
```

Leave it running, and start it again after a restart of the computer. `--keep-alive 24h` keeps the models loaded for a day after their last use, so answers come at once. Without it, they unload after 5 minutes and the next request waits.

## Start the proxy

In another terminal (add `sudo` before `docker` if your user needs it):

```sh
docker run -d --name wyoming-openai --restart unless-stopped --network=host \
  -e STT_OPENAI_URL=http://127.0.0.1:8000/v1 \
  -e STT_MODELS=kitten-asr-tiny \
  -e TTS_OPENAI_URL=http://127.0.0.1:8000/v1 \
  -e TTS_MODELS=kitten-tts-nano-0.8 \
  -e TTS_STREAMING_MODELS=kitten-tts-nano-0.8 \
  -e "TTS_VOICES=Bella Jasper Luna Bruno Rosie Hugo Kiki Leo" \
  ghcr.io/roryeckel/wyoming_openai:0.11.0
```

`TTS_VOICES` lists the voices that you can choose in Home Assistant. Keep it: without it, you get OpenAI's voice names, which all sound the same here.

The proxy listens on port 10300 and has no password. Use it only on a network you trust, and never forward the port from your router. If Home Assistant is on another computer, allow TCP port 10300 through the firewall.

## Add it to Home Assistant

Find this computer's network address. It is usually the first one printed.

```sh
hostname -I
```

In Home Assistant:

1. Open **Settings > Devices & services**, choose **Add integration** and pick **Wyoming Protocol**.
2. Enter that address as the host and `10300` as the port.
3. Open **Settings > Voice assistants** and add an assistant with language English, speech-to-text **openai**, text-to-speech **openai-streaming** and a voice.
4. Choose **Set as preferred** in its menu.

Talk to it with the Assist button in the Home Assistant app. A web browser allows the microphone only on `https://` or `http://localhost`. To control a device by voice, first expose it to Assist.

## Other voices

To use [Kokoro](models/kokoro.md) for speech, pull it.

```sh
export PATH="${MULTIMODAL_PREFIX:-$HOME/.local}/bin:$PATH"
multimodal pull kokoro
```

Then run `docker rm -f wyoming-openai` and start the proxy again with `TTS_MODELS=kokoro`, `TTS_STREAMING_MODELS=kokoro` and `TTS_VOICES=af_heart am_michael`. Kokoro's first answer is slow while it loads. Reload the Wyoming Protocol integration and choose the voice again in your assistant.

To see the voices of a model:

```sh
curl -fsS 'http://127.0.0.1:8000/v1/audio/voices?model=kokoro'
```

## If it does not work

`docker logs wyoming-openai` shows the proxy's messages and errors. The terminal with `multimodal serve` shows each request it received and its status.
