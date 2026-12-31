# Whisper large-v3-turbo speech-to-text

## Run it

Save a recording as `speech.wav` or download this sample.

```sh
curl -fsSL https://raw.githubusercontent.com/ggml-org/whisper.cpp/d2c6f05a46dacf663e357bcf0ed40f542a72825d/samples/jfk.wav -o speech.wav
```

Pull the model, then start [`multimodal serve`](../server.md) in another terminal for the HTTP examples.

```sh
multimodal pull whisper-large-v3-turbo
multimodal serve
```

### Transcription

The model also answers to `whisper-1`, the name that OpenAI clients send.

```sh
multimodal run whisper-large-v3-turbo speech.wav
```

```sh
curl -fsS http://127.0.0.1:8000/v1/audio/transcriptions \
  -F model=whisper-large-v3-turbo -F file=@speech.wav \
  -F response_format=text
```

For your microphone, use `multimodal listen whisper-large-v3-turbo`.

### Languages

Set a language hint, such as `en` for English.

```sh
multimodal run whisper-large-v3-turbo speech.wav --language en
```

```sh
curl -fsS http://127.0.0.1:8000/v1/audio/transcriptions \
  -F model=whisper-large-v3-turbo -F file=@speech.wav \
  -F language=en -F response_format=text
```

### Prompting

Give names or spellings that the recording uses. With `condition_on_previous_text`, they apply only to the start.

```sh
multimodal run whisper-large-v3-turbo speech.wav --set prompt=Kennedy
```

```sh
curl -fsS http://127.0.0.1:8000/v1/audio/transcriptions \
  -F model=whisper-large-v3-turbo -F file=@speech.wav \
  -F prompt=Kennedy -F response_format=text
```

### Subtitles and timestamps

Write SRT subtitles. Use `.vtt` and `response_format=vtt` for WebVTT.

```sh
multimodal run whisper-large-v3-turbo speech.wav -o speech.srt
```

```sh
curl -fsS http://127.0.0.1:8000/v1/audio/transcriptions \
  -F model=whisper-large-v3-turbo -F file=@speech.wav \
  -F response_format=srt -o speech.srt
```

For the start and end of each word, ask for `word` in verbose JSON. Use `segment` for each segment.

```sh
multimodal run whisper-large-v3-turbo speech.wav --set timestamps=word -o words.verbose_json
```

```sh
curl -fsS http://127.0.0.1:8000/v1/audio/transcriptions \
  -F model=whisper-large-v3-turbo -F file=@speech.wav \
  -F 'timestamp_granularities[]=word' -F response_format=verbose_json -o words.verbose_json
```

Word timestamps do not work together with `vad`. On Android and iOS they need the load option `"word_timestamps": true`. On ROCm they are not verified.

### Streaming

Print the text while it is decoded. How soon the first text arrives depends on the device.

```sh
multimodal run whisper-large-v3-turbo speech.wav --stream
```

```sh
curl -fsSN http://127.0.0.1:8000/v1/audio/transcriptions \
  -F model=whisper-large-v3-turbo -F file=@speech.wav \
  -F stream=true
```

### Translation

This asks for English text from a Spanish recording, `spanish.wav`. OpenAI did not train the turbo model to translate, so expect Spanish text back. The web page does not offer translation.

```sh
multimodal run whisper-large-v3-turbo spanish.wav --language es --task translate
```

```sh
curl -fsS http://127.0.0.1:8000/v1/audio/translations \
  -F model=whisper-large-v3-turbo -F file=@spanish.wav \
  -F language=es -F response_format=text
```

### Your own weights

Use your own GGUF of Whisper large-v3-turbo. The tag must match its precision.

```sh
multimodal run whisper-turbo:f16 speech.wav --set weights=turbo-f16.gguf
```

For HTTP, put the file in `~/.multimodal/addons` on the server (`%LOCALAPPDATA%\multimodal\addons` on Windows, or `$MULTIMODAL_HOME/addons` if set). Everyone who can use the server can then select it.

```sh
curl -fsS http://127.0.0.1:8000/v1/audio/transcriptions \
  -F model=whisper-turbo:f16 -F weights=turbo-f16.gguf -F file=@speech.wav
```

To convert a whisper.cpp F16 `.bin` file, run the [converter](../../models/whisper/ggml/tools/whisper_gguf.py) from the repository root.

```sh
python3 -m venv venv
. venv/bin/activate
python -m pip install gguf==0.17.1 numpy==1.26.4
python models/whisper/ggml/tools/whisper_gguf.py convert ggml-model.bin turbo-f16.gguf
```

A fine-tune of this model in OpenAI's `.pt` format also needs `torch==2.8.0`, and our F16 GGUF as a template. It must keep the original vocabulary and sizes.

```sh
python models/whisper/ggml/tools/whisper_gguf.py convert-pt my-turbo.pt whisper-large-v3-turbo-f16.gguf my-turbo.gguf
```

## Settings

Set these with `--set name=value`.

| Setting | What it does | Default | HTTP |
| --- | --- | --- | --- |
| `temperature` | Randomness, 0 to 1 | 0 | `temperature` |
| `beam_size` | Beams to search, 1 to 8. 1 is greedy. A larger one than before is refused if memory is short | chosen by the server | `beam_size` |
| `vad` | Skips silence | false | `vad` |
| `vad_threshold` | How sure it must be that a sound is speech, 0 to 1 | | `vad_threshold` |
| `condition_on_previous_text` | Gives each 30-second part the text before it, for steadier names. Sentences can then repeat, or one after a pause can be lost | false | `control={"condition_on_previous_text":true}` |
| `flash_attention` | `true` or `false` for the whole model. Best set with `multimodal serve --set` | chosen by the device | `flash_attention` |
| `diarizer` | Puts speakers on the transcript: see [Who said what](../cli.md#who-said-what) | none | `diarizer` |

`flash_attention` is read when the model loads: start the server with it, or send it with every request.

On a CPU with 16 or more cores, `--threads 8` can be faster than the usual 4.

## Precisions and memory

Choose a precision with a suffix, such as `whisper-large-v3-turbo:q8_0`. Pull it first to use it over HTTP.

| Precision | Download | Memory |
| --- | --- | --- |
| `f32` | 3.2 GB | 3.5 to 4.3 GB |
| `f16` (default), `bf16` | 1.6 GB | 2 to 2.5 GB |
| `q8_0` | 0.9 GB | 1.3 to 1.8 GB |
| `q4_k` | 0.5 GB | 0.9 to 1.4 GB |

[Build from source](../build.md) · [iPhone setup](../hardware/iphone.md)
