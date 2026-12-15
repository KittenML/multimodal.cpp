# Cohere Transcribe 2.0

## Run it

Save a mono recording as `speech.wav` or download this sample.

```sh
curl -fsSL https://raw.githubusercontent.com/ggml-org/whisper.cpp/d2c6f05a46dacf663e357bcf0ed40f542a72825d/samples/jfk.wav -o speech.wav
```

Use a Linux x86-64 CPU development build with the shared ggml 1.2 SDK and `-DMM_MODELS='stub;cohere_asr' -DMM_BUILD_SERVER=ON`. Put the full BF16 pack at `cohere-transcribe-2.0-bf16.gguf` in your working directory. The pack is pending in the [KittenML GGUF repository](https://huggingface.co/KittenML/multimodal.cpp-ggufs).

CUDA, ROCm, Metal and Vulkan builds still need device verification.

### Transcription

Give Cohere a recording up to 35 seconds long. The runner returns buffered text.

```sh
multimodal-cli --model cohere-transcribe-2.0 --device-kind cpu --lanes config/lanes.json \
  --pack cohere-transcribe-2.0-bf16.gguf --audio speech.wav
```

For HTTP, run the [development server](../server.md) with a CPU model entry named `cohere-transcribe-2.0`, `backend` set to `multimodal`, and `pack` set to the local GGUF.

```sh
curl -fsS http://127.0.0.1:8000/v1/audio/transcriptions \
  -F model=cohere-transcribe-2.0 -F file=@speech.wav \
  -F response_format=text
```

### Languages

Omit the language to detect it automatically. Use `--language en` on the CLI or `language=en` over HTTP to select English. English and Spanish were verified on Linux CPU.

### Transcript mode

Use `transcript_mode` to choose `clean` or `verbatim`. The default is `verbatim`.

```sh
curl -fsS http://127.0.0.1:8000/v1/audio/transcriptions \
  -F model=cohere-transcribe-2.0 -F file=@speech.wav \
  -F 'control={"transcript_mode":"clean"}' -F response_format=text
```

Long-audio chunking, VAD, beam search, timestamps, forced alignment, batching and streaming are pending.

### iPhone

Build the experimental app with the **Release packages** workflow using `only_ios=true` and `ios_runners=cohere_asr`. CPU and Metal transcription on iPhone still need device verification. [iPhone setup](../hardware/iphone.md)

## Precisions and memory

The experimental runner uses the full BF16 GGUF. A Linux CPU run used about 4.2 GiB of peak host memory. [Benchmarks](../benchmarks.md)

[Build from source](../build.md)
