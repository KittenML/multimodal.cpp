# Whisper speech-to-text

Whisper writes down what is said in a recording.

## Models

| Model | Precisions |
| --- | --- |
| `whisper-large-v3-turbo` | `f16` (default), `f32`, `bf16`, `q8_0`, `q4_k` |
| `whisper-large-v3` | `f16` (default), `f32`, `bf16`, `q8_0`, `q4_k` |
| `whisper-small` | `f16` (default), `f32`, `bf16`, `q8_0`, `q4_k` |
| `whisper-base` | `f16` (default), `f32`, `bf16`, `q8_0`, `q4_k` |

- Turbo also answers to `whisper-1`, the name OpenAI clients send. The examples below use Turbo; the other names work the same way.
- Base and small are quicker and use less memory, with more mistakes. Large-v3 is the slowest.
- Base, small and large-v3 are tested on Linux x86-64, on the CPU and on NVIDIA GPUs. [Prepare them first](#base-small-and-large-v3).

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

### Base, small and large-v3

These are converted on your computer from OpenAI's checkpoint. You need a checkout of this repository, Python, Git and [uv](https://docs.astral.sh/uv/). `pull` prints the command and the folder to copy the result to.

```sh
multimodal pull whisper-small
python3 tools/get_model.py whisper-small --backend cpu --precision f16
mkdir -p ~/.cache/multimodal/converted/whisper-small/f16
cp packs/whisper-small/cpu-f16/* ~/.cache/multimodal/converted/whisper-small/f16/
multimodal run whisper-small speech.wav
```

The same file serves the CPU and the GPU. For another precision, change `f16` in the command and in both folders.

### Transcription

Use a local audio recording to generate a plain-text transcript.

CLI:

```sh
multimodal run whisper-large-v3-turbo speech.wav
```

HTTP:

```sh
curl -fsS http://127.0.0.1:8000/v1/audio/transcriptions \
  -F model=whisper-large-v3-turbo -F file=@speech.wav \
  -F response_format=text
```

### Local weights

Pass the path to a compatible Whisper Turbo GGUF and select its precision.

- An explicit tag must match the precision declared by the file. On a mismatch, the CLI suggests the correct tag.
- The CLI starts a local runner for the request.

```sh
multimodal run whisper-turbo:f16 speech.wav --set "weights=Local Models/turbo-f16.gguf"
```

For a whisper.cpp large-v3-turbo F16 `.bin` file, run the [converter](../../models/whisper/ggml/tools/whisper_gguf.py) from the repository root. The default CPU backend can use the result.

```sh
python -m pip install gguf==0.17.1 numpy==1.26.4
python models/whisper/ggml/tools/whisper_gguf.py convert ggml-model.bin turbo-f16.gguf
python models/whisper/ggml/tools/whisper_gguf.py verify turbo-f16.gguf ggml-model.bin
multimodal run whisper-turbo:f16 speech.wav --device cpu --set weights=turbo-f16.gguf
```

For HTTP, put the file in the server’s add-ons directory. Anyone who can use this server can select it by name.

| Server | Add-ons directory |
| --- | --- |
| Default | `~/.multimodal/addons` |
| Windows | `%LOCALAPPDATA%\multimodal\addons` |
| `$MULTIMODAL_HOME` set | `$MULTIMODAL_HOME/addons` |

```sh
curl -fsS http://127.0.0.1:8000/v1/audio/transcriptions \
  -F model=whisper-turbo:f16 -F weights=turbo-f16.gguf -F file=@speech.wav
```

For an OpenAI-format large-v3-turbo fine-tune (`dims` and `model_state_dict`), use the catalog F16 GGUF as a template.

- The converter keeps its tokenizer and mel filters and replaces every weight from the checkpoint.
- This requires the original vocabulary and model dimensions.

```sh
python -m pip install torch==2.8.0 gguf==0.17.1 numpy==1.26.4
python models/whisper/ggml/tools/whisper_gguf.py convert-pt my-turbo.pt whisper-large-v3-turbo-f16.gguf my-turbo.gguf
multimodal run whisper-turbo:f16 speech.wav --set weights=my-turbo.gguf
```

### Languages

Set a language hint, such as `en` for English. `yue` (Cantonese) works with `whisper-large-v3-turbo` and `whisper-large-v3`; base and small do not have it.

CLI:

```sh
multimodal run whisper-large-v3-turbo speech.wav --language en
```

HTTP:

```sh
curl -fsS http://127.0.0.1:8000/v1/audio/transcriptions \
  -F model=whisper-large-v3-turbo -F file=@speech.wav \
  -F language=en -F response_format=text
```

### Prompting

Give names or spellings the recording uses. They apply to each part of it. With the [text before as context](#text-before-as-context), they apply only to the start.

CLI:

```sh
multimodal run whisper-large-v3-turbo speech.wav --set prompt=Kennedy
```

HTTP:

```sh
curl -fsS http://127.0.0.1:8000/v1/audio/transcriptions \
  -F model=whisper-large-v3-turbo -F file=@speech.wav \
  -F prompt=Kennedy -F response_format=text
```

### Text before as context

Whisper reads a long recording in parts of 30 seconds and writes each one down on its own. To give it the text before each part, for steadier names and punctuation, turn this on. A sentence can then repeat for minutes, or a sentence after a pause can be left out.

CLI:

```sh
multimodal run whisper-large-v3-turbo speech.wav --set condition_on_previous_text=true
```

HTTP:

```sh
curl -fsS http://127.0.0.1:8000/v1/audio/transcriptions \
  -F model=whisper-large-v3-turbo -F file=@speech.wav \
  -F 'control={"condition_on_previous_text":true}' -F response_format=text
```

### Segment timestamps

Request start and end times for each segment in verbose JSON.

CLI:

```sh
multimodal run whisper-large-v3-turbo speech.wav --set timestamps=segment -o speech.verbose_json
```

HTTP:

```sh
curl -fsS http://127.0.0.1:8000/v1/audio/transcriptions \
  -F model=whisper-large-v3-turbo -F file=@speech.wav \
  -F 'timestamp_granularities[]=segment' -F response_format=verbose_json -o speech.verbose_json
```

### Subtitles

Write SRT subtitles from segment timestamps. Use `.vtt` and `response_format=vtt` for WebVTT.

CLI:

```sh
multimodal run whisper-large-v3-turbo speech.wav --set timestamps=segment -o speech.srt
```

HTTP:

```sh
curl -fsS http://127.0.0.1:8000/v1/audio/transcriptions \
  -F model=whisper-large-v3-turbo -F file=@speech.wav \
  -F 'timestamp_granularities[]=segment' -F response_format=srt -o speech.srt
```

### Streaming

Linux CPU can return text events from an uploaded recording. How soon partial text arrives depends on the backend.

CLI:

```sh
multimodal run whisper-large-v3-turbo speech.wav --stream
```

HTTP:

```sh
curl -fsSN http://127.0.0.1:8000/v1/audio/transcriptions \
  -F model=whisper-large-v3-turbo -F file=@speech.wav \
  -F stream=true
```

### Live audio

```sh
multimodal listen whisper-turbo
```

Your own program sends sound over the [live transcription](../server.md#websocket-speech-and-live-transcription). On an NVIDIA GPU, `multimodal serve` takes up to eight live sessions at once and writes their sentences in turn. On other devices it takes one, and the next session waits.

### Translation

Save a Spanish recording as `spanish.wav` to request English output. Turbo can return the original language, so the web page does not offer translation with it. `whisper-base`, `whisper-small` and `whisper-large-v3` translate to English.

CLI:

```sh
multimodal run whisper-large-v3-turbo spanish.wav --language es --task translate
```

HTTP:

```sh
curl -fsS http://127.0.0.1:8000/v1/audio/translations \
  -F model=whisper-large-v3-turbo -F file=@spanish.wav \
  -F language=es -F response_format=text
```

### Weight precision

Choose a precision with a model suffix. Pull `whisper-large-v3-turbo:q8_0` before requesting it over HTTP.

CLI:

```sh
multimodal run whisper-large-v3-turbo:q8_0 speech.wav
```

HTTP:

```sh
curl -fsS http://127.0.0.1:8000/v1/audio/transcriptions \
  -F model=whisper-large-v3-turbo:q8_0 -F file=@speech.wav -F response_format=text
```

### Word timestamps

Request start and end times for each word in verbose JSON. They come from the same copy of the model as the text: after each part, the words are aligned to the audio.

- Word timestamps do not use VAD, and `vad=true` with them is refused.
- Android and iOS need the load option `"word_timestamps": true`.
- They remain unverified on ROCm.
- On a [standalone server](../build.md#development-builds), the load option `"word_timestamps": false` refuses them.

CLI:

```sh
multimodal run whisper-large-v3-turbo speech.wav --set timestamps=word -o words.verbose_json
```

HTTP:

```sh
curl -fsS http://127.0.0.1:8000/v1/audio/transcriptions \
  -F model=whisper-large-v3-turbo -F file=@speech.wav \
  -F 'timestamp_granularities[]=word' -F response_format=verbose_json -o words.verbose_json
```

## Precisions and memory

| `f16` (default) on | Memory |
| --- | --- |
| CUDA | About 2.4 GB of device memory |
| Metal | 1.9 GB of process memory |

See `multimodal show whisper-large-v3-turbo` for other memory figures.

| `f16` model | NVIDIA device memory | CPU memory |
| --- | --- | --- |
| `whisper-base` | 0.8 GB | 0.3 GB |
| `whisper-small` | 1.3 GB | 0.8 GB |
| `whisper-large-v3` | 4.8 GB | 4.1 GB |

## Whisper notes

### Flash attention

| `flash_attention` | Effect |
| --- | --- |
| Not set | NVIDIA GPUs use flash attention in the decoder for requests without word timestamps, and answer sooner |
| `flash_attention=false` | Every request uses explicit attention |
| `flash_attention=true` | Flash attention in the encoder and the decoder |

The setting is read when the model loads. Start the server with `multimodal serve --set flash_attention=false`, or send it with every request, over HTTP as `flash_attention` or with `multimodal run ... --set flash_attention=false`.

### Faster on a many-core CPU

Whisper uses 4 CPU threads by default. On a CPU with 16 or more cores, try 8.

```sh
multimodal run whisper-large-v3-turbo speech.wav --threads 8
```

On a Ryzen 9 7950X, a 5-second recording takes 3.9 seconds instead of 6.2. Other programs running at the same time can get slower.

### Larger beam size

A request with a larger `beam_size` than any before is refused when there is no room for the larger cache (at the default beam size of 5: 70 MiB for Turbo, 560 MiB for large-v3). This is because whisper.cpp cannot recover if growing it fails.

[Build from source](../build.md) · [Licences](../licences.md) · [iPhone setup](../hardware/iphone.md)
