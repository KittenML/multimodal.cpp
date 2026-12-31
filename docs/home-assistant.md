# Use it with Home Assistant

Speak to [Home Assistant](https://www.home-assistant.io/) and hear it answer, with speech and transcription running on your own computer. [wyoming_openai](https://github.com/roryeckel/wyoming_openai) passes Home Assistant's voice requests (the Wyoming protocol) to `multimodal serve`.

Tested with Home Assistant in Docker, wyoming_openai 0.11.0 and Multimodal.cpp 0.1.5, all on one Linux x86-64 computer with 4 CPUs and no GPU. English only. Audio was sent from files, not from a microphone, and Home Assistant was set up through its API.

You need a Linux computer with Docker on the same network as Home Assistant. It does not have to be the computer that runs Home Assistant, but only the one-computer setup was tested. The two models are about 1 GB to download.

## Start Multimodal.cpp

```sh
curl -fsSL https://raw.githubusercontent.com/KittenML/multimodal.cpp/main/install.sh | sh
export PATH="${MULTIMODAL_PREFIX:-$HOME/.local}/bin:$PATH"
multimodal pull kitten-asr-tiny
multimodal pull kitten-tts-nano-0.8
multimodal serve --keep-alive 24h
```

Leave it running. It does not start again by itself after a restart of the computer. `--keep-alive 24h` keeps the models loaded for a day after their last use. Without it they unload after 5 minutes, and the next request waits for them to load again.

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

Keep `TTS_VOICES`. Without it Home Assistant lists OpenAI's voice names, and they all sound the same here.

The proxy listens on port 10300 and has no password, so use it only on a network you trust. Never forward port 10300 from your router, and do not open it on a computer with a public address. Multimodal.cpp itself stays reachable from this computer only. If Home Assistant is on another computer, allow TCP port 10300 through this computer's firewall.

## Add it to Home Assistant

Find this computer's network address. It is usually the first one printed:

```sh
hostname -I
```

In Home Assistant:

1. Open **Settings > Devices & services**, choose **Add integration** and pick **Wyoming Protocol**.
2. Enter that address as the host and `10300` as the port.
3. Open **Settings > Voice assistants** and add an assistant with language English, speech-to-text **openai**, text-to-speech **openai-streaming** and a voice. Then choose **Set as preferred** in its menu, or pick this assistant at the top of the Assist window.

Talk to it with the Assist button. A web browser only allows the microphone on `https://` or `http://localhost`, so use the Home Assistant app or set up HTTPS. To control a device by voice, first expose it to Assist.

On the 4-CPU test computer, a command of 2 to 3 seconds was written down 0.7 to 0.9 seconds after it ended, and the proxy began sending a short answer after 0.2 to 0.3 seconds. The request that has to load the transcription model first took 1.4 to 2.4 seconds.

## Other voices

To use [Kokoro](models/kokoro.md) for speech, pull it:

```sh
export PATH="${MULTIMODAL_PREFIX:-$HOME/.local}/bin:$PATH"
multimodal pull kokoro
```

Then run `docker rm -f wyoming-openai` and start the proxy again with `TTS_MODELS=kokoro`, `TTS_STREAMING_MODELS=kokoro` and `TTS_VOICES=af_heart am_michael`. Reload the Wyoming Protocol integration and choose the voice again in your assistant. Kokoro took about 10 seconds to load on the test computer, so its first answer is slow.

To see the voices of a model:

```sh
curl -fsS 'http://127.0.0.1:8000/v1/audio/voices?model=kokoro'
```

## If it does not work

`docker logs wyoming-openai` shows the proxy's messages and errors. The terminal with `multimodal serve` shows each request it received and its status.
