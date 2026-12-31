# IndicConformer 600M speech-to-text

## Run it

Save a Hindi recording as `hindi.wav` or download this sample.

```sh
curl -fsSL https://raw.githubusercontent.com/rockerritesh/omnivoice-tts.cpp/5f69b9cfccdd7b4ebb0a44c91552f623230afa6a/samples/hi.wav -o hindi.wav
```

Pull the model, then start [`multimodal serve`](../server.md) in another terminal for the HTTP examples.

```sh
multimodal pull indic-conformer-nemo-hi --device cpu
multimodal pull indic-conformer --device cpu
multimodal serve --device cpu
```

### Transcription

`indic-conformer-nemo-hi` is Hindi on a CPU: Linux, Windows or a Mac with Apple silicon. It shares its download with `indic-conformer:f32`.

```sh
multimodal run indic-conformer-nemo-hi hindi.wav --device cpu -o hindi.txt
```

```sh
curl -fsS http://127.0.0.1:8000/v1/audio/transcriptions \
  -F model=indic-conformer-nemo-hi -F file=@hindi.wav \
  -F language=hi -F response_format=text -o hindi.txt
```

### CTC decoding

`indic-conformer` uses CTC by default.

```sh
multimodal run indic-conformer hindi.wav --set decoder=ctc
```

```sh
curl -fsS http://127.0.0.1:8000/v1/audio/transcriptions \
  -F model=indic-conformer -F file=@hindi.wav \
  -F 'control={"decoder":"ctc"}' -F response_format=text
```

### Languages

Hindi (`hi`) is the language that you can select.

```sh
multimodal run indic-conformer hindi.wav --language hi
```

```sh
curl -fsS http://127.0.0.1:8000/v1/audio/transcriptions \
  -F model=indic-conformer -F file=@hindi.wav \
  -F language=hi -F response_format=text
```

### RNNT decoding

Choose RNNT in place of CTC. It works on a Linux CPU.

```sh
multimodal run indic-conformer hindi.wav --language hi --set decoder=rnnt
```

```sh
curl -fsS http://127.0.0.1:8000/v1/audio/transcriptions \
  -F model=indic-conformer -F file=@hindi.wav \
  -F language=hi -F 'control={"decoder":"rnnt"}' -F response_format=text
```

### Timestamps

On Linux CPU, get one segment for the recording. With CTC, you can also get the start and end of each word.

```sh
multimodal run indic-conformer hindi.wav --language hi --set timestamps=segment -o hindi.verbose_json
```

```sh
curl -fsS http://127.0.0.1:8000/v1/audio/transcriptions \
  -F model=indic-conformer -F file=@hindi.wav \
  -F language=hi -F 'timestamp_granularities[]=segment' -F response_format=verbose_json -o hindi.verbose_json
```

```sh
multimodal run indic-conformer hindi.wav --language hi --set decoder=ctc --set timestamps=word -o hindi-words.verbose_json
```

```sh
curl -fsS http://127.0.0.1:8000/v1/audio/transcriptions \
  -F model=indic-conformer -F file=@hindi.wav -F language=hi \
  -F 'control={"decoder":"ctc"}' -F 'timestamp_granularities[]=word' \
  -F response_format=verbose_json -o hindi-words.verbose_json
```

## Precisions and memory

| Model | Precisions | Memory on a CPU | On a GPU |
| --- | --- | --- | --- |
| `indic-conformer-nemo-hi` | `f32` | 2.5 GB | |
| `indic-conformer` | `f32`, `bf16`, `f16`, `q8_0` (default), `q4_k` | 2.5 GB | 2.9 to 3.6 GB |

Choose a precision with a suffix, such as `indic-conformer:f32`. The weights are MIT. [Licences](../licences.md)
