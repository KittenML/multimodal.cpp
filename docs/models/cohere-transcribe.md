# Cohere Transcribe 2.0

Experimental. Cohere Transcribe 2.0 runs from a source build on Linux x86-64 CPU. It transcribes one recording of any length per request. Beam search, sampling, configurable token limits, word timestamps, forced alignment, batch requests and provisional updates are not yet supported.

## Run it

Save a mono recording as `speech.wav` or download this sample.

```sh
curl -fsSL https://raw.githubusercontent.com/ggml-org/whisper.cpp/d2c6f05a46dacf663e357bcf0ed40f542a72825d/samples/jfk.wav -o speech.wav
```

### Build

The build below uses a baseline x86-64 binary. ggml selects a compatible CPU module at runtime, from the baseline module through SSE4.2, AVX, AVX2, AVX-512 and AMX variants depending on the processor.

From a [source checkout](../build.md#get-the-source), build the shared ggml library, then the CLI and server with the Cohere runner.

```sh
git clone https://github.com/ggml-org/ggml.git build/ggml
git -C build/ggml checkout 4b326040f9303c302abf1ab9703261be2286b167
cmake -S build/ggml -B build/ggml-build -G Ninja -DCMAKE_BUILD_TYPE=Release -DBUILD_SHARED_LIBS=ON \
  -DGGML_NATIVE=OFF -DGGML_CPU_ALL_VARIANTS=ON -DGGML_BACKEND_DL=ON \
  -DGGML_BUILD_TESTS=OFF -DGGML_BUILD_EXAMPLES=OFF
cmake --build build/ggml-build --parallel 2
cmake --install build/ggml-build --prefix "$PWD/build/ggml-sdk"
cmake --preset cpu -B build/cohere -DMM_CPU_ISA=GENERIC -DMM_MODELS='stub;cohere_asr' -DMM_BUILD_SERVER=ON \
  -DCMAKE_PREFIX_PATH="$PWD/build/ggml-sdk"
cmake --build build/cohere --parallel 2
cmake --install build/cohere --prefix "$HOME/.local/cohere"
export PATH="$HOME/.local/cohere/bin:$PATH"
```

### Weights

The Cohere GGUF is not yet published in the [KittenML GGUF repository](https://huggingface.co/KittenML/multimodal.cpp-ggufs). Convert the publisher checkpoint locally with [`uv`](https://docs.astral.sh/uv/) and Python 3.11 or later. The conversion needs about 8.5 GB of free disk.

```sh
uvx --from huggingface_hub hf download CohereLabs/cohere-transcribe-2.0 \
  --revision e7a14c47621a0b2f905fe22e42f601ac0e218201 --local-dir build/cohere-checkpoint
python3 tools/convert_cohere_transcribe_gguf.py build/cohere-checkpoint cohere-transcribe-2.0-bf16.gguf
```

The converter checks the checkpoint digest and prints the SHA-256 of the 4.3 GB BF16 pack, `b75612cb41f967c1c6a5350a338021abb4f6b5c747165f27fcc8d2ccd5240711`. Run the commands below from the directory holding the pack and `speech.wav`.

### Transcription

Give Cohere a recording of any length. The runner returns buffered text for up to 35 seconds.

```sh
multimodal-cli --model cohere-transcribe-2.0 --device-kind cpu \
  --pack cohere-transcribe-2.0-bf16.gguf --audio speech.wav
```

For HTTP, save this configuration as `cohere.json` in the same directory as the pack.

```json
{
  "engines": {"cpu": {"device_kind": "cpu"}},
  "models": [{
    "name": "cohere-transcribe-2.0",
    "backend": "multimodal",
    "engine": "cpu",
    "pack": "cohere-transcribe-2.0-bf16.gguf"
  }]
}
```

Start the server in another terminal.

```sh
multimodal-server --config cohere.json
```

```sh
curl -fsS http://127.0.0.1:8000/v1/audio/transcriptions \
  -F model=cohere-transcribe-2.0 -F file=@speech.wav \
  -F response_format=text
```

### Long recordings

Recordings longer than 35 seconds are split into chunks of up to 35 seconds, cut at the quietest point of the last 5 seconds of each chunk, as Cohere's reference processor does. Each chunk's text is returned as a segment when it is ready: the CLI prints one line per chunk, and over HTTP `stream=true` sends each chunk as a `transcript.text.delta` event.

### Languages

Omit the language to detect it automatically. Use `--language en` on the CLI or `language=en` over HTTP to select English. The supported codes are `ar`, `de`, `el`, `en`, `es`, `fr`, `it`, `ja`, `ko`, `nl`, `pl`, `pt`, `vi` and `zh`.

### Transcript mode

Use `transcript_mode` to choose `clean` or `verbatim`. The default is `verbatim`. On the CLI, pass `--control '{"transcript_mode":"clean"}'`.

```sh
curl -fsS http://127.0.0.1:8000/v1/audio/transcriptions \
  -F model=cohere-transcribe-2.0 -F file=@speech.wav \
  -F 'control={"transcript_mode":"clean"}' -F response_format=text
```

[Build from source](../build.md)
