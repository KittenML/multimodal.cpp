# Qwen3-ForcedAligner

Qwen3-ForcedAligner finds when every word of a transcript is said. Give it a recording and its text, and it returns the start and end of each word, in steps of 80 ms. It knows Chinese, Cantonese, English, French, German, Italian, Japanese, Korean, Portuguese, Russian and Spanish.

## Run it

Save a recording as `speech.wav` or download this sample.

```sh
curl -fsSL https://raw.githubusercontent.com/ggml-org/whisper.cpp/d2c6f05a46dacf663e357bcf0ed40f542a72825d/samples/jfk.wav -o speech.wav
```

Pull the model, then start [`multimodal serve`](../server.md) in another terminal for the HTTP examples.

```sh
multimodal pull qwen3-forced-aligner
multimodal serve
```

### Word times

```sh
multimodal run qwen3-forced-aligner speech.wav --language en \
  --set 'align_text=And so, my fellow Americans, ask not what your country can do for you, ask what you can do for your country.'
```

```sh
curl -fsS http://127.0.0.1:8000/v1/audio/alignments \
  -F model=qwen3-forced-aligner -F file=@speech.wav -F language=en \
  -F 'text=And so, my fellow Americans, ask not what your country can do for you, ask what you can do for your country.'
```

The answer has the text and its `words`, each with `word`, `start` and `end` in seconds. Punctuation belongs to no word. A recording can be up to 5 minutes long, the limit its publisher gives. Towards that length a few words in a hundred are placed wrongly, here as with the publisher's own code, so cut a long recording and its text into shorter parts when every time matters.

To time a transcript that is in a file, use `--set "align_text=$(cat transcript.txt)"` or `-F 'text=<transcript.txt'`.

### Subtitles

Write one cue for each word as SRT or WebVTT.

```sh
multimodal run qwen3-forced-aligner speech.wav --language en \
  --set 'align_text=And so, my fellow Americans, ask not what your country can do for you, ask what you can do for your country.' \
  -o words.srt
```

```sh
curl -fsS http://127.0.0.1:8000/v1/audio/alignments \
  -F model=qwen3-forced-aligner -F file=@speech.wav -F language=en -F response_format=srt \
  -F 'text=And so, my fellow Americans, ask not what your country can do for you, ask what you can do for your country.' -o words.srt
```

### Languages

`language` decides how a text without spaces between its words is cut: `ja` finds the words of a Japanese text, `ko` splits Korean words from their endings, and for all others a word ends at a space. Chinese characters are timed one by one in every language. The codes are `de`, `en`, `es`, `fr`, `it`, `ja`, `ko`, `pt`, `ru`, `yue` and `zh`; the HTTP routes also take the names, such as `Japanese`.

### With other tools

The model also works on the [transcription route](../server.md#post-v1audiotranscriptions), with the transcript in `control`. That way a client made for speech recognition can use it.

```sh
curl -fsS http://127.0.0.1:8000/v1/audio/transcriptions \
  -F model=qwen3-forced-aligner -F file=@speech.wav -F language=en \
  -F 'control={"align_text":"And so, my fellow Americans, ask not what your country can do for you, ask what you can do for your country."}' \
  -F 'timestamp_granularities[]=word' -F response_format=verbose_json
```

### Many recordings

Send requests at the same time: recordings that wait are aligned together, up to 64 at once on a GPU. On a CPU the model computes on one thread per physical core, up to 8, unless `--threads` says otherwise.

## Precisions and memory

| Precision | Download | GPU memory | CPU memory |
|---|---|---|---|
| `bf16` (default) | 1.9 GB | 2.4 GB | 1.7 GB |
| `f16` | 1.9 GB | 2.4 GB | 1.7 GB |
| `f32` | 1.9 GB | 6.5 GB | 1.7 GB |
| `q8_0` | 1.0 GB | 1.7 GB | 1.0 GB |

`f32` takes about 3.6 GB on a short recording and grows with its length, to 6.5 GB at 5 minutes. The other precisions change little.

The publisher's weights are `bf16`. It runs on a CPU under Linux, macOS, Windows, Android and iOS, on the GPU of a Mac or an iPhone (Metal), on an NVIDIA card (CUDA) under Linux x86-64 or Windows, and on an AMD card (ROCm) under Linux x86-64. On an iPhone use the GPU: it is many times faster than the CPU there. The weights are [Apache-2.0](https://huggingface.co/Qwen/Qwen3-ForcedAligner-0.6B). [Licences](../licences.md)

[Build from source](../build.md)
