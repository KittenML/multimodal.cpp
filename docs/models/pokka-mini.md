# Pokka Mini

[Pokka Mini 1.1](https://huggingface.co/bgub/pokka/tree/1d01f1defb43f71f35869675f0dd00be3a366ed1) turns English text into 24 kHz speech with preset voices. It runs on Linux x86-64, on the CPU or an NVIDIA GPU.

## Prepare the model

Convert the publisher's checkpoint in a checkout of this repository.

```sh
pip install huggingface_hub numpy
python3 tools/convert_pokka_mini_gguf.py --precision f32
```

It prints `FOLDER:` and a path. Copy that file to the folder named by:

```sh
multimodal pull pokka-mini
```

## Run it

```sh
multimodal run pokka-mini 'Hello there.' -o speech.wav
```

Start [`multimodal serve`](../server.md) in another terminal for the HTTP examples.

```sh
curl -fsS http://127.0.0.1:8000/v1/audio/speech \
  -H 'Content-Type: application/json' \
  -d '{"model":"pokka-mini","input":"Hello there.","response_format":"wav"}' \
  -o speech.wav
```

Numbers, dates, money and common units are read out. A word written as `[word](/IPA/)` is said as given.

### Preset voices

The default voice is `en-us-f`. Others: `en-au-m`, `en-gb-f`, `en-gb-m`, `en-gb-m2`, `en-gb-m3`, `en-intl-f`, `en-intl-m`, `en-us-f2`, `en-us-m` and `en-us-m2`. `language` is `en-US` (default), `en-GB` or `en-AU`.

```sh
multimodal run pokka-mini 'Hello there.' --voice en-gb-f --language en-GB -o speech.wav
```

```sh
curl -fsS http://127.0.0.1:8000/v1/audio/speech \
  -H 'Content-Type: application/json' \
  -d '{"model":"pokka-mini","input":"Hello there.","voice":"en-gb-f","language":"en-GB","response_format":"wav"}' \
  -o speech.wav
```

### Sampling

```sh
multimodal run pokka-mini 'Hello there.' --seed 1 --set temperature=0.5 -o speech.wav
```

### Streaming

Audio arrives as 16-bit PCM while the model is still speaking.

```sh
multimodal run pokka-mini 'Hello there. How are you today?' --stream -o speech.pcm
```

```sh
curl -fsSN http://127.0.0.1:8000/v1/audio/speech \
  -H 'Content-Type: application/json' \
  -d '{"model":"pokka-mini","input":"Hello there. How are you today?","stream":true,"response_format":"pcm"}' \
  -o speech.pcm
```

## Precisions

`f32` is the default. `f16` and `q8_0` use less memory; convert with `--precision f16` or `--precision q8_0` and name the model `pokka-mini:f16` or `pokka-mini:q8_0`.

## Not supported yet

Support is partial: no voice cloning, no languages other than English, no word timestamps.
