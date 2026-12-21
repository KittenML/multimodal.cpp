# IndicConformer 600M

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

The Hindi CTC pack runs on Linux x86-64 CPU.

```sh
multimodal run indic-conformer-nemo-hi hindi.wav --device cpu -o hindi.txt
```

```sh
curl -fsS http://127.0.0.1:8000/v1/audio/transcriptions \
  -F model=indic-conformer-nemo-hi -F file=@hindi.wav \
  -F language=hi -F response_format=text -o hindi.txt
```

### CTC decoding

The multilingual GGUF uses CTC by default. Select the decoder explicitly with `--set decoder=ctc`.

```sh
multimodal run indic-conformer hindi.wav --device cpu --set decoder=ctc
```

```sh
curl -fsS http://127.0.0.1:8000/v1/audio/transcriptions \
  -F model=indic-conformer -F file=@hindi.wav \
  -F 'control={"decoder":"ctc"}' -F response_format=text
```

### Languages

Select Hindi with `hi` on Linux CPU. Hindi is the available language setting for this pack in the CLI.

```sh
multimodal run indic-conformer hindi.wav --device cpu --language hi
```

```sh
curl -fsS http://127.0.0.1:8000/v1/audio/transcriptions \
  -F model=indic-conformer -F file=@hindi.wav \
  -F language=hi -F response_format=text
```

### RNNT decoding

Choose RNNT with the multilingual GGUF on a compatible build, including Linux CPU builds with GGUF support.

```sh
multimodal run indic-conformer hindi.wav --device cpu --language hi --set decoder=rnnt
```

```sh
curl -fsS http://127.0.0.1:8000/v1/audio/transcriptions \
  -F model=indic-conformer -F file=@hindi.wav \
  -F language=hi -F 'control={"decoder":"rnnt"}' -F response_format=text
```

### Timestamps

On Linux CPU, the multilingual GGUF returns a segment spanning the recording. With CTC decoding, you can also request word offsets.

```sh
multimodal run indic-conformer hindi.wav --device cpu --language hi --set timestamps=segment -o hindi.verbose_json
```

```sh
curl -fsS http://127.0.0.1:8000/v1/audio/transcriptions \
  -F model=indic-conformer -F file=@hindi.wav \
  -F language=hi -F 'timestamp_granularities[]=segment' -F response_format=verbose_json -o hindi.verbose_json
```

```sh
multimodal run indic-conformer hindi.wav --device cpu --language hi --set decoder=ctc --set timestamps=word -o hindi-words.verbose_json
```

```sh
curl -fsS http://127.0.0.1:8000/v1/audio/transcriptions \
  -F model=indic-conformer -F file=@hindi.wav -F language=hi \
  -F 'control={"decoder":"ctc"}' -F 'timestamp_granularities[]=word' \
  -F response_format=verbose_json -o hindi-words.verbose_json
```

## Precisions and memory

The Hindi CPU checkpoint uses F32 and needs about 2.8 GB. The multilingual GGUF checkpoint has `f32`, `bf16`, `f16`, `q8_0` (default) and `q4_k` weights. The standalone multilingual ONNX pack requires accepting the publisher's terms and authenticating with Hugging Face.

For the [standalone Linux Hindi pack](../build.md#development-builds), keep `"mode": "ort-cpu"` in the model entry of `server.json`. The catalog and `tools/get_model.py indic --backend cpu --public-nemo` set it.
