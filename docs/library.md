# Use it from your own program

The Linux and macOS downloads carry a C library for speech and transcription: `include/multimodal.h`, a CMake package in `lib/cmake/multimodal`, and one `libmultimodal` per folder under `libexec/multimodal`. Releases up to v0.1.4 do not include the header or the CMake package. Windows and Android are not covered.

Images and video are not in the C API. Use the [HTTP API](server.md) for those.

## Which folder holds which model

A folder holds only its own models, and every folder's library exports the same names, so **a program links exactly one folder**. To use two, run two programs, or use `multimodal serve`.

| Folder | Model names for `mm_model_load` |
|---|---|
| `kitten-tts` | `kitten` (KittenTTS 0.8, and KittenTTS 2 Mini, Nano and Pico) |
| `kokoro` | `kokoro` (`kokoro-ggml` on a Mac GPU) |
| `ggml-tts` | `omnivoice`, `breeze`, `drama`, `kitten-tts-2-gguf` |
| `qwen-tts` | `qwen3-tts-base-native`, `qwen3-tts-custom-native` |
| `turbo` | `chatterbox-turbo` |
| `kitten2` | `kitten2` (KittenTTS 2 ternary; CUDA and ROCm downloads) |
| `vieneu` | `vieneu-v3-turbo` |
| `kyutai`, `mithi`, `sano` | the folder's name |
| `kitten-asr` | `kitten-asr-tiny`, `kitten-asr-small-enhanced`, `kitten-asr-medium-enhanced` |
| `whisper` | `whisper-turbo` (Whisper Large v3 Turbo) |
| `cohere-asr` | `cohere-transcribe-2.0`, `cohere-transcribe-2.0-nano`, `nemotron-3.5-asr-streaming`, `ast-audioset` (sound labels) |
| `gguf-asr` | `parakeet`, `qwen3-asr` |
| `indic` | `indic-conformer` |

`sano` is GPL-3.0-or-later ([licences](licences.md)): a program that links it has to follow that licence.

Not every download has every folder, or every model of a folder; see the [hardware guides](../README.md#run-on-your-hardware). Where the CUDA, ROCm and Mac downloads have both `<folder>` and `<folder>-cpu`, the first is for the GPU and the second for the CPU.

## Build the examples

[`examples/c`](../examples/c) has two programs: `transcribe` (KittenASR) and `speak` (KittenTTS). You need a C compiler and CMake 3.16 or newer.

```sh
git clone https://github.com/KittenML/multimodal.cpp
mm=$(dirname "$(dirname "$(readlink -f "$(command -v multimodal)")")")
cmake -S multimodal.cpp/examples/c -B build -DCMAKE_PREFIX_PATH="$mm"
cmake --build build
```

`$mm` is the folder of the installed download. For an archive you extracted yourself, use that folder.

`multimodal pull` downloads a model. With `--json` it also prints the folder the files are in.

```sh
folder() { multimodal pull "$1" --json | sed 's/.*"output_path":"\([^"]*\)".*/\1/'; }
tts=$(folder kitten-tts-nano-0.8:f32)/KittenTTS-0.8-GGUF
asr=$(folder kitten-asr-tiny:bf16)/KittenASR-Tiny-GGUF/bf16

build/speak kitten "$tts/kitten-tts-nano-0.8-f32.gguf" "Hello from my own program." hello.wav \
  "{\"input\":\"text\",\"phonemizer_data\":\"$tts/phonemizer-data-en.tar\"}"

"$mm/bin/ffmpeg" -v error -i hello.wav -ar 16000 -ac 1 -c:a pcm_s16le hello16.wav
build/transcribe kitten-asr-tiny "$asr" hello16.wav '{"runtime":"native"}'
```

To use Whisper and Kokoro instead, build against their folders:

```sh
cmake -S multimodal.cpp/examples/c -B build-whisper -DCMAKE_PREFIX_PATH="$mm" \
  -DTRANSCRIBE_RUNNER=whisper -DSPEAK_RUNNER=kokoro
cmake --build build-whisper

kokoro=$(folder kokoro:f32)/Kokoro-82M-GGUF/kokoro-82m-f32.gguf
whisper=$(folder whisper-turbo:f16)/Whisper-Large-v3-Turbo-GGUF/whisper-large-v3-turbo-f16.gguf

build-whisper/speak kokoro "$kokoro" "Hello from my own program." kokoro.wav '{"threads":8,"instances":1}'
"$mm/bin/ffmpeg" -v error -i kokoro.wav -ar 16000 -ac 1 -c:a pcm_s16le kokoro16.wav
build-whisper/transcribe whisper-turbo "$whisper" kokoro16.wav
```

## In your own project

```cmake
find_package(multimodal REQUIRED COMPONENTS kitten-tts)
target_link_libraries(app PRIVATE multimodal::kitten-tts)
target_compile_definitions(app PRIVATE MM_LANES_JSON="${multimodal_LANES_JSON}")
```

If you `cmake --install` your program, set `CMAKE_INSTALL_RPATH_USE_LINK_PATH` to `ON` first, or it will not find the library.

[`multimodal.h`](../core/include/multimodal.h) documents every call. Things to know:

- Set `mm_engine_config.lanes_json` to `multimodal_LANES_JSON`. Without it most models fail to load with `no active backend`.
- The model name, `pack` and `options_json` of each model are in `server_config` in its [`models/catalog`](../models/catalog) file: `plugin` (else `name`) is the model name, `options` is `options_json`, `$file:X` is `X` under the folder `multimodal pull` prints, and `$dir:X` is the folder that holds `X`.
- KittenTTS needs the `options_json` shown above. Without it, it reads your text as phonemes: the call succeeds and the speech is nonsense.
- On the CPU, `kokoro` without options takes a thread and a set of working buffers for every core it sees. With many cores that is gigabytes of memory, and in a container limited to fewer CPUs it takes minutes to load. Pass `{"threads":8,"instances":1}`.
- `MM_DEVICE_AUTO` can pick the CPU even in a GPU download. Ask for `MM_DEVICE_CUDA`, `MM_DEVICE_HIP` or `MM_DEVICE_METAL` to use the GPU (the last argument of the examples: `cuda`, `hip` or `metal`; Kokoro's model on a Mac GPU is `kokoro-ggml`).
- `indic-conformer` needs `mm_asr_params.language` on every request (the last argument of `transcribe`, for example `hi`).
- For transcription, send 16 kHz mono float32 samples (`MM_AUDIO_IN_PCM_F32`). Not every model decodes files or other sample formats.
