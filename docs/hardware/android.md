# Android

## What you need

- A 64-bit ARM phone (`arm64-v8a`) with Android 10 or later.
- An ARMv8.2-A CPU with dot-product and FP16 instructions (Cortex-A55, Cortex-A75 or newer).
- One of these shells:
  - [Termux](https://termux.dev) on the phone.
  - `adb` from Android Platform Tools on a computer, with USB debugging turned on.

The Android package:

- runs models on the phone's CPU, so no driver is needed, and
- includes the same `multimodal` CLI as the desktop packages, plus FFmpeg and eSpeak NG.

An Android emulator on an x86-64 computer can't run these packages: its ARM translation has no dot-product instructions.

## Install with Termux

```sh
pkg install curl
curl -fsSL https://raw.githubusercontent.com/KittenML/multimodal.cpp/main/install.sh | sh
export PATH="${MULTIMODAL_PREFIX:-$HOME/.local}/bin:$PATH"
```

- The installer detects Termux and picks the `android-arm64` archive.
- Models are cached in `~/.cache/multimodal`.
- See [Install](../install.md) for the install location and how to uninstall.

## Install with adb

Download the Android archive on your computer, copy it to the phone and unpack it.

```sh
gh release download --repo KittenML/multimodal.cpp --pattern '*-android-arm64.tar.gz'
adb push multimodal-*-android-arm64.tar.gz /data/local/tmp/multimodal.tar.gz
adb shell 'mkdir -p /data/local/tmp/multimodal && tar xzf /data/local/tmp/multimodal.tar.gz -C /data/local/tmp/multimodal'
```

A [smaller build](../build.md#smaller-builds) of your own has the engine name in its file name. Push that file instead of the download, for example `adb push dist/multimodal-local-android-arm64-kokoro.tar.gz /data/local/tmp/multimodal.tar.gz`.

Run the CLI from `adb shell`. Models are cached in `/data/local/tmp/multimodal/cache`.

```sh
adb shell
export PATH=/data/local/tmp/multimodal/bin:$PATH
cd /data/local/tmp
```

## Run

The commands are the same as on a desktop.

```sh
multimodal run kokoro "Hello" -o hello.wav
multimodal run whisper-turbo speech.wav
```

- The first run downloads the model.
- By default the CLI uses the phone's performance cores. To set the thread count, use `--threads N`.
- Over adb, copy the output to your computer with `adb pull /data/local/tmp/hello.wav`.
- See the [CLI reference](../cli.md).

To serve the [HTTP API](../server.md), run `multimodal serve` on the phone. Over adb, forward the port to your computer first.

```sh
adb forward tcp:8000 tcp:8000
curl http://127.0.0.1:8000/v1/models
```

## Converted models

Some models are prepared on a computer and then copied to the phone. The first `run` of such a model on the phone prints the command to use.

```sh
multimodal run minimax-h3-image "A red kite over a grassy field" -o kite.png
```

```text
error: minimax-h3-image:bf16 needs conversion
hint: on a computer with a Multimodal.cpp checkout, run: python3 tools/get_model.py minimax-h3 --backend cpu; then copy the contents of the folder it prints (FOLDER) to /data/local/tmp/multimodal/cache/converted/minimax-h3-image/bf16 (over adb: adb push FOLDER/. /data/local/tmp/multimodal/cache/converted/minimax-h3-image/bf16)
```

1. Run the command from the hint on the computer.
2. Copy the folder it prints to the path in the hint. Over adb, use the `adb push` command from the hint. In Termux the path is under `~/.cache/multimodal/converted`.

After that, `multimodal list` shows the model as pulled and `run` works as usual. To remove the converted files, use `multimodal rm minimax-h3-image:bf16`.

## Models

Every catalog model runs on the phone's CPU except the distilled LTX-2.5 (`ltx-2.5-distilled`). `multimodal` refuses the distilled LTX-2.5 before it downloads anything.

| Kind | Models |
|---|---|
| Speech | BreezeTTS 2, Chatterbox Turbo and its voice cloning, Drama3 Small, KittenTTS 0.8 and 2, Kokoro, Kyutai TTS, Mithi V1 Flash, OmniVoice, Qwen3-TTS Base and CustomVoice, Sano, VieNeu V3 Turbo, VoxCPM2 |
| Transcription | Cohere Transcribe 2.0 and 2.0 Nano, IndicConformer 600M and NeMo Hindi, KittenASR Tiny, Small Enhanced and Medium Enhanced, Moonshine Streaming, Nemotron 3.5 ASR, Parakeet TDT 0.6B v3 and Parakeet Ultra, Qwen3-ASR 0.6B, TinyASR, Whisper base, small, large-v3 and large-v3-turbo |
| Speaker diarization | Nemotron 3 Diarization, pyannote Community-1 |
| Sound classification | AST AudioSet |
| Music | ACE-Step 1.5 (`q8_0` by default) |
| Speaker embedding | WeSpeaker ResNet34-LM |
| Word timestamps | Qwen3-ForcedAligner 0.6B |
| Image | FLUX.2 Klein 4B §, FLUX.3 Klein, Ideogram 4.6 dev §, MiniMax-H3-Image ‡, MOSS-Image SFT §, Qwen Image 2.1, Qwen Image 2.1 Turbo §, Z-Image Turbo § |
| Video | LTX-2.5, Wan2.1 T2V 1.3B, Wan2.2 TI2V-5B |
| Background removal | BiRefNet Lite |
| Upscaling | Real-ESRGAN |

‡ Converted on a computer; see [Converted models](#converted-models). Run `multimodal list --all` for model IDs and `multimodal show <model>` for precisions.

§ Needs a phone with 16 GB of memory; the model page gives the precisions that ran. FLUX.2 Klein 4B needs it at its default `q8_0`. Smaller settings made a picture on the 12 GB Galaxy S25:

| Model | With | Picture |
|---|---|---|
| FLUX.2 Klein 4B | `q4_k` | 512x512 |
| Z-Image Turbo | `--text-encoder q4_k` | 512x512 |
| Qwen Image 2.1 Turbo | `q4_k` | 512x512 |
| Ideogram 4.6 dev | `q4_k` and `--text-encoder q4_k` | 256x256 |

## Results on phones

| Phone | Chip | RAM | Android |
|---|---|---|---|
| Galaxy S25 | Snapdragon 8 Elite | 12 GB | 16 |
| Pixel 9 | Google Tensor G4 | 12 GB | 16 |
| Galaxy S24 | Snapdragon 8 Gen 3 | 8 GB | 14 |
| Galaxy A36 | Snapdragon 6 Gen 3 | 6 GB | 16 |
| Galaxy A16 | MediaTek Helio G99 | 4 GB | 14 |

Seconds for one `multimodal run` on the phone's CPU, after `pull`.

| Task | Input or output |
|---|---|
| Transcription | An 11-second English clip |
| Speech | One sentence |
| Image and video | 128×128 with 4 steps (video: 9 frames) |

- × means the weights are more than 1.5 times the phone's RAM.
- — means not run on that phone.

| Model | Task | Galaxy S25 | Pixel 9 | Galaxy S24 | Galaxy A36 | Galaxy A16 |
|---|---|---|---|---|---|---|
| Cohere Transcribe 2.0 | transcribe (bf16) | 6.8 s | 16.3 s | 55.6 s | 64.8 s | — |
| Cohere Transcribe 2.0 | transcribe (q8_0) | 4.8 s | 12.1 s | 7.2 s | 23.3 s | 40.2 s |
| Cohere Transcribe 2.0 | transcribe (q4_k) | 3.4 s | 11.3 s | 7.1 s | 10.8 s | 31.4 s |
| Cohere Transcribe 2.0 Nano | transcribe (bf16) | 1.5 s | 7.9 s | 23.2 s | 7.0 s | 7.9 s |
| Cohere Transcribe 2.0 Nano | transcribe (q8_0) | 1.4 s | 6.2 s | 3.2 s | 4.9 s | 5.2 s |
| Cohere Transcribe 2.0 Nano | transcribe (q4_k) | 1.5 s | 6.3 s | 3.2 s | 3.6 s | 6.0 s |
| IndicConformer 600M | transcribe (q4_k) | 2.7 s | 4.7 s | 3.5 s | 7.8 s | 40.8 s |
| IndicConformer 600M NeMo Hindi CTC | transcribe (f32) | 2.9 s | 5.3 s | 6.3 s | 13.7 s | 29.0 s |
| KittenASR Medium Enhanced | transcribe (bf16) | 92.3 s | 89.2 s | 311.2 s | 452.0 s | 582.3 s |
| KittenASR Medium Enhanced | transcribe (int8) | — | 10.3 s | — | — | — |
| KittenASR Medium Enhanced | transcribe (int4) | — | 9.4 s | — | — | — |
| KittenASR Small Enhanced | transcribe (bf16) | 31.0 s | 33.8 s | 28.4 s | 38.5 s | 75.9 s |
| KittenASR Small Enhanced | transcribe (int8) | — | 5.2 s | — | — | — |
| KittenASR Small Enhanced | transcribe (int4) | — | 5.3 s | — | — | — |
| KittenASR Tiny | transcribe (bf16) | 12.6 s | 14.7 s | 11.7 s | 15.7 s | 30.1 s |
| KittenASR Tiny | transcribe (int8) | — | 3.2 s | — | — | — |
| KittenASR Tiny | transcribe (int4) | — | 3.1 s | — | — | — |
| Parakeet TDT 0.6B v3 | transcribe (q4_k) | 2.5 s | 2.9 s | 3.9 s | 2.9 s | 6.5 s |
| Qwen3-ASR 0.6B | transcribe (q4_k) | 2.8 s | 6.1 s | 13.9 s | 5.8 s | 11.7 s |
| Whisper large-v3-turbo | transcribe (q4_k) | 12.4 s | 30.1 s | 23.9 s | 37.9 s | 53.0 s |
| BreezeTTS 2 | tts (q4_k) | — | — | 25.6 s | — | — |
| Chatterbox Turbo | tts (q4_k) | 8.7 s | 14.1 s | 11.9 s | 18.3 s | 50.1 s |
| Drama3 Small | tts (iq3_xxs) | — | — | — | × | × |
| KittenTTS 2 GGUF | tts (q8_0) | — | — | — | 396.1 s | — |
| KittenTTS 2 GGUF | tts (ternary) | 10.6 s | 14.4 s | 10.2 s | 21.1 s | 40.8 s |
| KittenTTS 2 Mini | tts (int4) | — | — | — | 6.3 s | — |
| KittenTTS 2 Nano | tts (int4) | — | — | — | 2.2 s | — |
| KittenTTS 2 Pico | tts (int4) | — | — | — | 1.7 s | — |
| KittenTTS Micro 0.8 | tts (f32) | — | — | — | 3.0 s | — |
| KittenTTS Mini 0.8 | tts (f32) | — | — | — | 4.0 s | — |
| KittenTTS Nano 0.8 | tts (f32) | — | — | — | 2.1 s | — |
| KittenTTS Nano 0.8 | tts (int8) | — | — | — | 2.9 s | — |
| Kokoro-82M | tts (q4_k) | — | — | — | 4.1 s | — |
| OmniVoice | tts (q8_0) | — | — | — | 124.8 s | — |
| Qwen3-TTS 12Hz Base | clone (q8_0) | — | — | 15.1 s | — | — |
| Qwen3-TTS 12Hz CustomVoice | tts (q4_k) | — | — | 5.8 s | — | — |
| Sano (Amy) | tts (f32) | — | — | 0.6 s | — | — |
| FLUX.3 Klein | i2i (q4_k) | 137.6 s | — | — | — | — |
| Qwen Image 2.1 | t2i (q4_k) | × | × | × | × | × |
| LTX-2.5 | t2v (q4_k) | × | × | × | × | × |
| Wan2.2 TI2V-5B | t2v (q4_k) | 683.4 s | — | — | — | — |

### Streaming

`kitten-tts-2-gguf:ternary` streams on a phone, but none of these phones keeps up reliably, so playback pauses. Making 11 seconds of speech with a running `multimodal serve`:

| | Galaxy S25 | Pixel 9 | Galaxy S24 | Galaxy A36 | Galaxy A16 |
|---|---|---|---|---|---|
| Time to first audio | 0.6 to 1.1 s | 1.3 s | 0.9 s | 1.5 s | 3.8 s |
| Time to finish | 9 to 14 s | 17 s | 13 s | 23 s | 47 s |

## Benchmarks

Time to finish one request. Peak memory, real-time users and how we measured are on the [benchmark page](../benchmarks.md).

| Model | Device | Setup | Engine | Time to finish |
|---|---|---|---|---|
| Kokoro | Galaxy S25 | 32-bit | Multimodal.cpp<br>Original ONNX app | **717 ms**<br>820 ms |
| Kokoro | Galaxy S25 | 5 s of speech, 32-bit | Multimodal.cpp<br>audio.cpp | **1.28 s**<br>3.36 s |
| Chatterbox Turbo | Galaxy S25 | 32-bit | Multimodal.cpp<br>Original ONNX app | **3.05 s**<br>7.61 s |
| Chatterbox Turbo | Galaxy S25 | 4 s of speech, 8-bit | Multimodal.cpp<br>audio.cpp | **12.4 s**<br>13.5 s |
| Qwen3-TTS Base | Galaxy S25 | 8-bit | Multimodal.cpp<br>audio.cpp | **3.47 s**<br>7.66 s |
| Qwen3-TTS CustomVoice | Galaxy S25 | 8-bit | Multimodal.cpp<br>audio.cpp | **9.84 s**<br>17.6 s |
| Qwen3-TTS 1.7B Base | Galaxy S25 | 8-bit | Multimodal.cpp<br>audio.cpp | **8.83 s**<br>17.4 s |
| Qwen3-TTS 1.7B VoiceDesign | Galaxy S25 | 8-bit | Multimodal.cpp<br>audio.cpp | **9.40 s**<br>16.5 s |
| BreezeTTS 2 | Galaxy S25 | 8-bit | Multimodal.cpp<br>audio.cpp | 19.7 s<br>20.3 s |
| Sano | Galaxy S25 | 32-bit | Multimodal.cpp<br>audio.cpp | **143 ms**<br>291 ms |
| VieNeu V3 Turbo | Galaxy S25 | 8-bit | Multimodal.cpp<br>audio.cpp | **701 ms**<br>1.26 s |
| OmniVoice | Galaxy S25 | 8-bit | Multimodal.cpp<br>audio.cpp | 45.7 s<br>**43.4 s** |
| KittenTTS 2 | Galaxy S25 | mixed (ternary) | Multimodal.cpp<br>audio.cpp | **4.82 s**<br>17.0 s |
| KittenTTS 2 | Galaxy S25 | 8-bit | Multimodal.cpp<br>audio.cpp | **12.6 s**<br>14.1 s |
| KittenTTS 2 Mini | Galaxy S25 | 8-bit | Multimodal.cpp<br>audio.cpp | **2.69 s**<br>4.44 s |
| KittenTTS Mini 0.8 | Galaxy S25 | 32-bit | Multimodal.cpp<br>audio.cpp | **2.21 s**<br>2.85 s |
| Whisper large-v3-turbo | Galaxy S25 | 16-bit | Multimodal.cpp<br>audio.cpp | **7.16 s**<br>9.98 s |
| Qwen3-ASR 0.6B | Galaxy S25 | 32-bit | Multimodal.cpp<br>audio.cpp | **4.50 s**<br>5.22 s |
| Qwen3-ASR 0.6B | Galaxy S25 Ultra | 32-bit | Multimodal.cpp<br>audio.cpp | **3.92 s**<br>4.58 s |
| Parakeet TDT 0.6B v3 | Galaxy S25 | 32-bit | Multimodal.cpp<br>audio.cpp | **1.21 s**<br>1.59 s |
| Nemotron 3.5 ASR | Galaxy S25 | 32-bit | Multimodal.cpp<br>audio.cpp<br>NeMo-⁠Speech.cpp | **1.25 s**<br>1.52 s<br>4.36 s |
| Nemotron 3.5 ASR | Galaxy S25 | 16-bit, F16 | Multimodal.cpp<br>audio.cpp<br>NeMo-⁠Speech.cpp | **785 ms**<br>1.05 s<br>3.96 s |
| Nemotron 3.5 ASR | Galaxy S25 | 16-bit, BF16 | Multimodal.cpp<br>audio.cpp<br>NeMo-⁠Speech.cpp | **1.20 s**<br>14.8 s<br>21.9 s |
| Nemotron 3.5 ASR | Galaxy S25 | 8-bit | Multimodal.cpp<br>audio.cpp<br>NeMo-⁠Speech.cpp | **932 ms**<br>1.31 s<br>2.43 s |
| IndicConformer 600M | Galaxy S25 | 32-bit | Multimodal.cpp<br>IndicConformer.cpp<br>Original ONNX app | **1.09 s**<br>1.70 s<br>1.21 s |
| Cohere Transcribe 2.0 | Galaxy S25 | 8-bit | Multimodal.cpp<br>audio.cpp | **2.98 s**<br>3.89 s |
| Cohere Transcribe 2.0 Nano | Galaxy S25 | 8-bit | Multimodal.cpp<br>audio.cpp | **572 ms**<br>910 ms |
| Moonshine Streaming Tiny | Galaxy S25 | 32-bit | Multimodal.cpp<br>audio.cpp | **360 ms**<br>399 ms |
| Moonshine Streaming Small | Galaxy S25 | 32-bit | Multimodal.cpp<br>audio.cpp | **1.10 s**<br>1.54 s |
| Moonshine Streaming Medium | Galaxy S25 | 32-bit | Multimodal.cpp<br>audio.cpp | **2.16 s**<br>2.89 s |
| KittenASR Tiny | Galaxy S25 | 8-bit | Multimodal.cpp<br>audio.cpp | **1.01 s**<br>7.33 s |
| AST AudioSet | Galaxy S25 | 32-bit | Multimodal.cpp<br>audio.cpp<br>PyTorch | **1.29 s**<br>2.78 s<br>1.51 s |
| AST AudioSet | Galaxy S25 | 16-bit, F16 | Multimodal.cpp<br>audio.cpp<br>PyTorch | **1.40 s**<br>1.82 s<br>11.1 s |
| AST AudioSet | Galaxy S25 | 16-bit, BF16 | Multimodal.cpp<br>audio.cpp<br>PyTorch | **1.39 s**<br>20.0 s<br>4.56 s |
| AST AudioSet | Galaxy S25 | 8-bit | Multimodal.cpp<br>audio.cpp<br>PyTorch | **1.27 s**<br>1.96 s<br>1.46 s |
| WeSpeaker ResNet34-LM | Galaxy S25 | 32-bit | Multimodal.cpp<br>audio.cpp | **206 ms**<br>1.04 s |
| Nemotron 3 Diarization | Galaxy S25 | 60 s, 32-bit | Multimodal.cpp<br>audio.cpp | **2.29 s**<br>2.67 s |
| Qwen Image 2.1 | Galaxy S25 | 512x512, 4-bit | Multimodal.cpp<br>stable-⁠diffusion.cpp | 990 s<br>**968 s** |
| FLUX.3 Klein | Galaxy S25 | 512x512, 4-bit | Multimodal.cpp<br>stable-⁠diffusion.cpp | **473 s**<br>693 s |
| Z-Image Turbo | Galaxy S25 | 512x512, 4-bit | Multimodal.cpp<br>stable-⁠diffusion.cpp | **729 s**<br>758 s |
| FLUX.2 Klein | Galaxy S25 | 512x512, 4-bit | Multimodal.cpp<br>stable-⁠diffusion.cpp | 523 s<br>**467 s** |
| Qwen Image 2.1 Turbo | Galaxy S25 | 512x512, 4-bit | Multimodal.cpp<br>stable-⁠diffusion.cpp | 681 s<br>**667 s** |
| Wan2.2 TI2V-5B | Galaxy S25 | tiny test clip, 4-bit | Multimodal.cpp<br>stable-⁠diffusion.cpp | **47.6 s**<br>152 s |

## Build into an Android app

On a Linux x86-64 host you need:

- CMake 3.28+, Ninja, a JDK, `patchelf` and `zip`.
- NDK r27c or newer in `ANDROID_NDK`.

Build the AAR.

```sh
cmake --preset android
cmake --build --preset android
bash packaging/android/build_aar.sh
```

The AAR targets `arm64-v8a` and API 24 or later. The default build includes Kokoro.

1. Add the AAR in `dist` to your app as a file dependency.
2. Include the native libraries required by the selected model plugins.
3. Copy the bundled model registry to an app-private file and pass its path to `new Engine(0, null, registryPath)`.
4. Call `Engine.load` with the model ID, pack path and optional JSON model options.

The Java API also provides `Model.transcribe` with prompt, timestamps and model-specific controls when the matching transcription plugin is built.
