# TinyASR speech-to-text

TinyASR transcribes 73 languages, from recordings or from live audio. It can identify which one is spoken and break a
long transcript into paragraphs.

## Models

| Model | Precisions |
| --- | --- |
| `tinyasr` | `int4` (default), `f32`, `f16`, `bf16`, `q8_0`, `q4_k` |

The `int4` download is 46 MiB and covers English, Russian and Ukrainian. Other [languages](#languages) add one file each. The weights are [Apache-2.0](https://huggingface.co/TelegramMessenger/TinyASR/tree/0b8ad96c026b90e3d47e20fa2b3d7b0c87a68239). [Licences](../licences.md)

## Run it

Save a recording as `speech.wav` or download this sample.

```sh
curl -fsSL https://raw.githubusercontent.com/ggml-org/whisper.cpp/d2c6f05a46dacf663e357bcf0ed40f542a72825d/samples/jfk.wav -o speech.wav
```

Pull the model, then start [`multimodal serve`](../server.md) in another terminal for the HTTP examples.

```sh
multimodal pull tinyasr
multimodal serve
```

### Transcription

CLI:

```sh
multimodal run tinyasr speech.wav
```

HTTP:

```sh
curl -fsS http://127.0.0.1:8000/v1/audio/transcriptions \
  -F model=tinyasr -F file=@speech.wav -F language=en -F response_format=text
```

### Languages

The language is a code from this table; `en` is the default. An HTTP request has to name it, as in the requests on this
page. English, Russian and Ukrainian (`en`, `ru`, `uk`) are in the model's own download. Every other line of the table
is one more file, the size of that download, fetched the first time you use one of its languages.

```sh
multimodal run tinyasr speech.wav --language de
```

To download a language ahead of use, or every language at once:

```sh
multimodal pull tinyasr --set language=de
multimodal pull tinyasr --extras
```

The publisher has one more file, for Persian with English in the same recording: `--set pack=en-fa` (HTTP
`-F 'control={"pack":"en-fa"}'`), with `--language fa` or `en`.

| Languages | Codes |
| --- | --- |
| Afrikaans, Danish, Dutch, Icelandic, Norwegian (Bokmål and Nynorsk), Swedish | `af`, `da`, `nl`, `is`, `no`, `nb`, `nn`, `sv` |
| Albanian, Romanian | `ro`, `sq` |
| Amharic | `am` |
| Arabic and dialects | `ar`, `ar-DZ`, `ar-EG`, `ar-Gulf`, `ar-IQ`, `ar-Levantine`, `ar-LY`, `ar-MA`, `ar-MR`, `ar-SD`, `ar-TN`, `ar-YE` |
| Armenian, Georgian | `hy`, `ka` |
| Assamese, Gujarati, Odia, Punjabi, Sinhala | `as`, `gu`, `or`, `pa`, `si` |
| Azerbaijani, Turkish | `az`, `tr` |
| Bashkir, Tatar | `ba`, `tt` |
| Belarusian | `be` |
| Bengali | `bn` |
| Bosnian, Bulgarian, Croatian, Macedonian, Serbian, Slovenian | `bs`, `bg`, `hr`, `mk`, `sr`, `sr-Latn`, `sl` |
| Burmese | `my` |
| Cantonese | `yue` |
| Chinese | `zh`, `zh-Hant` |
| Czech, Polish, Slovak | `cs`, `pl`, `sk` |
| Estonian, Finnish, Hungarian | `et`, `fi`, `hu` |
| French, German | `fr`, `de` |
| Greek | `el` |
| Hebrew | `he` |
| Hindi, Marathi, Urdu | `hi`, `hi-Deva`, `mr`, `mr-Deva`, `ur` |
| Indonesian, Malay | `id`, `ms` |
| Italian, Portuguese, Spanish | `it`, `pt`, `es` |
| Japanese | `ja`, `ja-Hira`, `ja-Kana` |
| Kannada, Malayalam, Tamil, Telugu | `kn`, `ml`, `ta`, `te` |
| Kazakh, Kyrgyz | `kk`, `ky` |
| Khmer | `km` |
| Korean | `ko` |
| Kurdish (Kurmanji and Sorani) | `ku`, `ku-Sorani` |
| Lao, Thai | `lo`, `th` |
| Latvian, Lithuanian | `lv`, `lt` |
| Mongolian | `mn` |
| Persian | `fa` |
| Tajik | `tg` |
| Turkmen | `tk` |
| Uzbek | `uz`, `uz-Cyrl`, `uz-Latin-Russian` |
| Vietnamese | `vi` |

With `auto`, TinyASR identifies the language from the speech, among the languages whose files are downloaded: English,
Russian and Ukrainian, and every other one you have pulled. It then uses that language's file, as if the request had
named it. With `pack`, it chooses among that file's languages. With `vad`, each turn of live audio is identified on its
own.

CLI:

```sh
multimodal run tinyasr speech.wav --language auto
```

HTTP:

```sh
curl -fsS http://127.0.0.1:8000/v1/audio/transcriptions \
  -F model=tinyasr -F file=@speech.wav -F language=auto -F response_format=verbose_json
```

A `verbose_json` answer names the language found. In live audio with `auto`, text starts after about 1 s of speech, or
later while the language is still uncertain.

`auto` needs a language identification file of 4.6 MiB, which is not part of the model's download. `multimodal run`
downloads it the first time. For `multimodal serve`, which downloads nothing by itself, or before going offline, get it
with `multimodal pull tinyasr --set language=auto`; the web page offers the download beside the Language setting.

### Paragraphs

TinyASR can break a transcript into lines and paragraphs.

CLI:

```sh
multimodal run tinyasr speech.wav --set paragraphs=true
```

HTTP:

```sh
curl -fsS http://127.0.0.1:8000/v1/audio/transcriptions \
  -F model=tinyasr -F file=@speech.wav -F language=en -F response_format=text \
  -F 'control={"paragraphs":true}'
```

- A transcript shorter than 300 characters, such as the sample's, gets no breaks.
- A break is a newline in the text. Word timestamps are the same with and without breaks.
- In live audio the segments arrive without breaks, and the final `text` has them when the session ends. With `vad`,
  each turn is formatted on its own, so short turns get no breaks.
- On the web page's microphone, the words show as you speak without breaks. After Stop the whole recording is
  transcribed again, without `vad` unless you turned it on, and that transcript has the breaks.

Paragraphs need a file of 0.9 MiB, which is not part of the model's download. `multimodal run` downloads it the first
time. For `multimodal serve`, or before going offline, get it with `multimodal pull tinyasr --set paragraphs=true`; the web page
offers the download beside the Paragraphs setting.

### Batch transcription

Give TinyASR up to 16 recordings at once. It returns one transcript per recording, in the order given.

```sh
multimodal run tinyasr --in audio=speech.wav --in audio=speech.wav
```

### Word timestamps

CLI:

```sh
multimodal run tinyasr speech.wav --set timestamps=word -o words.verbose_json
```

HTTP:

```sh
curl -fsS http://127.0.0.1:8000/v1/audio/transcriptions \
  -F model=tinyasr -F file=@speech.wav -F language=en \
  -F 'timestamp_granularities[]=word' -F response_format=verbose_json -o words.verbose_json
```

### Streaming

CLI:

```sh
multimodal run tinyasr speech.wav --stream
```

HTTP:

```sh
curl -fsSN http://127.0.0.1:8000/v1/audio/transcriptions \
  -F model=tinyasr -F file=@speech.wav -F language=en -F stream=true
```

For live audio, use the [WebSocket route](../server.md#websocket-speech-and-live-transcription)
`/v1/audio/transcriptions/stream`. Send this message first, then 16 kHz mono float32 audio as it is recorded. Text
arrives as `transcript.text.snapshot` events while you speak; a finished sentence is decoded a second time, and its
text can change then.

```json
{"type":"session.config","session":{"model":"tinyasr","language":"en"}}
```

When TinyASR scores an end of turn, the event's `snapshot` object includes `end_of_turn` (probability) and
`end_of_turn_at` (seconds from the start of the audio). A padded final frame can put the timestamp up to 40 ms
past the last sample.

With word timestamps enabled, a partial snapshot gives `open_word_count`, the number of leading entries in
`snapshot.words` from the second pass. The remaining entries come from the streaming pass.

On a slow computer, `"control":{"low_cpu":true}` in that message saves work during live audio.

### Beam size

The second pass searches four alternatives by default. `beam_size` takes 1 to 16.

```sh
multimodal run tinyasr speech.wav --set beam_size=1
```

### Context and hotwords

Names and rare words come out better when TinyASR knows to expect them. Give it a text about the recording, or the
words themselves.

CLI:

```sh
multimodal run tinyasr speech.wav --set prompt="A speech by President Kennedy"
multimodal run tinyasr speech.wav --set hotwords="Kennedy,fellow Americans"
```

HTTP:

```sh
curl -fsS http://127.0.0.1:8000/v1/audio/transcriptions \
  -F model=tinyasr -F file=@speech.wav -F language=en -F response_format=text \
  -F prompt="A speech by President Kennedy"
curl -fsS http://127.0.0.1:8000/v1/audio/transcriptions \
  -F model=tinyasr -F file=@speech.wav -F language=en -F response_format=text \
  -F 'control={"hotwords":"Kennedy,fellow Americans"}'
```

| Setting | What it takes |
| --- | --- |
| `prompt` | A description of the recording. Its rare words are favoured. |
| `context_title` | A title or names. Its words count the most. |
| `context_caption` | A caption. Its words count more than those of the description. |
| `hotwords` | Words and phrases to favour as they are written, separated by commas. |
| `context_score` | How strongly they are favoured, 1.3 by default. |

- On the command line each is a `--set` setting. Over HTTP, `prompt` is a field of its own and the others go in
  `control`.
- Give either `hotwords` or the texts, not both.
- The texts together can be up to 16 KiB, and so can the hotwords. Of the hotwords, the first 64 are used.
- A word that the model writes as a single token is common to it and is not favoured.
- A high `context_score` can put the words where they were not said.
- Context needs a `beam_size` above 1, as it is by default. In live audio it applies to the second decode of each
  sentence.

## Precisions and memory

`int4`, the default, is the publisher's quantized weights. The other precisions come from the publisher's float32 weights.
The default, `int4`, has no file for `hi`, `mr` and `ur` (with their script codes); use `tinyasr:q8_0` for them.
`q4_k` has no file for the languages `af`, `as`, `da`, `el`, `gu`, `he`, `hy`, `is`, `ja`, `ka`, `kk`, `kn`, `ky`,
`lt`, `lv`, `ml`, `nl`, `no`, `or`, `pa`, `ro`, `si`, `sq`, `sv`, `ta`, `te`, `vi` and `yue`; use `q8_0`.

```sh
multimodal run tinyasr:q8_0 speech.wav
```

| Tag | Download | Server memory, CPU | GPU memory, NVIDIA | Word errors, 30 LibriSpeech sentences on CPU |
| --- | --- | --- | --- | --- |
| `int4` | 46 MiB | 170 MiB | 630 MiB | 5.1% |
| `f32` | 243 MiB | 500 MiB | 800 MiB | 5.5% |
| `f16` | 124 MiB | 270 MiB | 720 MiB | 5.5% |
| `bf16` | 124 MiB | 280 MiB | 710 MiB | 5.5% |
| `q8_0` | 69 MiB | 230 MiB | 670 MiB | 5.6% |
| `q4_k` | 52 MiB | 210 MiB | 660 MiB | 5.6% |

- Memory is for one request at a time; it grows with the number of requests served at once.
- A server keeps the file it started with and the four language files used last, and unloads the others. Asked for
  eleven languages in turn, it stayed under 0.8 GB on the CPU in `int4` and 1.8 GB in `f32`; on an RTX 3060 it used up
  to 1 GB and 2 GB of the card.
- The publisher's own runtime made 5.1% word errors on the same sentences with its INT4 pack.
- On a CPU each request uses one thread unless the server's `threads` option says otherwise.
- On NVIDIA GPUs `f32` matrix maths uses the card's TF32 mode.

| Platform | Runs on |
| --- | --- |
| Linux x86-64 | CPU, an NVIDIA card (CUDA) or an AMD card (ROCm) |
| Linux ARM64 | CPU |
| Windows | CPU or CUDA |
| Apple silicon Macs | CPU or Metal |
| Android phones | CPU |
| iPhone | CPU or Metal |

## TinyASR notes

[Speed and memory](../benchmarks/tinyasr.md)

[Build from source](../build.md)
