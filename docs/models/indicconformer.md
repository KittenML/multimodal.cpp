# IndicConformer 600M speech-to-text

IndicConformer writes down what is said in a recording. The examples here use Hindi.

## Models

| Model | Precisions | What it is |
| --- | --- | --- |
| `indic-conformer-nemo-hi` | `f32` | Hindi with CTC, on Linux x86-64, Linux ARM64 and Windows CPUs or a Mac with Apple silicon |
| `indic-conformer` | `q8_0` (default), `f32`, `bf16`, `f16`, `q4_k` | Multilingual GGUF |

- `indic-conformer-nemo-hi` uses the F32 weights of `indic-conformer:f32`, so pulling both downloads them once.
- The standalone multilingual ONNX pack requires accepting the publisher's terms and authenticating with Hugging Face.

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

Transcribe Hindi with `indic-conformer-nemo-hi`.

CLI:

```sh
multimodal run indic-conformer-nemo-hi hindi.wav --device cpu -o hindi.txt
```

HTTP:

```sh
curl -fsS http://127.0.0.1:8000/v1/audio/transcriptions \
  -F model=indic-conformer-nemo-hi -F file=@hindi.wav \
  -F language=hi -F response_format=text -o hindi.txt
```

### CTC decoding

The multilingual GGUF uses CTC by default. Select the decoder explicitly with `--set decoder=ctc`.

CLI:

```sh
multimodal run indic-conformer hindi.wav --set decoder=ctc
```

HTTP:

```sh
curl -fsS http://127.0.0.1:8000/v1/audio/transcriptions \
  -F model=indic-conformer -F file=@hindi.wav \
  -F 'control={"decoder":"ctc"}' -F response_format=text
```

### Languages

Select Hindi with `hi` on Linux CPU. Hindi is the available language setting for this pack in the CLI.

CLI:

```sh
multimodal run indic-conformer hindi.wav --language hi
```

HTTP:

```sh
curl -fsS http://127.0.0.1:8000/v1/audio/transcriptions \
  -F model=indic-conformer -F file=@hindi.wav \
  -F language=hi -F response_format=text
```

### RNNT decoding

Choose RNNT with the multilingual GGUF on a compatible build, including Linux CPU builds with GGUF support.

CLI:

```sh
multimodal run indic-conformer hindi.wav --language hi --set decoder=rnnt
```

HTTP:

```sh
curl -fsS http://127.0.0.1:8000/v1/audio/transcriptions \
  -F model=indic-conformer -F file=@hindi.wav \
  -F language=hi -F 'control={"decoder":"rnnt"}' -F response_format=text
```

### Timestamps

On Linux CPU, the multilingual GGUF returns a segment spanning the recording. With CTC decoding, you can also request word offsets.

CLI:

```sh
multimodal run indic-conformer hindi.wav --language hi --set timestamps=segment -o hindi.verbose_json
```

HTTP:

```sh
curl -fsS http://127.0.0.1:8000/v1/audio/transcriptions \
  -F model=indic-conformer -F file=@hindi.wav \
  -F language=hi -F 'timestamp_granularities[]=segment' -F response_format=verbose_json -o hindi.verbose_json
```

CLI:

```sh
multimodal run indic-conformer hindi.wav --language hi --set decoder=ctc --set timestamps=word -o hindi-words.verbose_json
```

HTTP:

```sh
curl -fsS http://127.0.0.1:8000/v1/audio/transcriptions \
  -F model=indic-conformer -F file=@hindi.wav -F language=hi \
  -F 'control={"decoder":"ctc"}' -F 'timestamp_granularities[]=word' \
  -F response_format=verbose_json -o hindi-words.verbose_json
```

## Precisions and memory

| Model | Weights | Memory |
| --- | --- | --- |
| `indic-conformer-nemo-hi` | `f32` | About 2.8 GB |
| `indic-conformer` | `q8_0` (default), `f32`, `bf16`, `f16`, `q4_k` | |
