# iPhone

The `multimodal` command on Linux, Windows or macOS runs models on an iPhone connected with a USB cable.

- The model runs in the Multimodal runner app on the phone.
- Prompts, input files and outputs stay on the computer, so every command works as it does on the computer.

## What you need

- An iPhone with iOS 17.4 or later and a cable.
- An Apple ID. A free Apple ID works.

| Computer | Setup |
|---|---|
| Linux | Install `usbmuxd`, for example `sudo apt install usbmuxd`. The downloaded signing tool needs glibc 2.38 or newer, such as Ubuntu 24.04, so this does not work from Debian 12 |
| Windows | Install Apple Devices from the Microsoft Store, or iTunes |
| macOS | Nothing else. With Xcode installed, multimodal uses `xcrun devicectl` and also supports iOS 17.0 to 17.3 |

## Run

Connect the iPhone, unlock it and tap **Trust**. Then run a model with `--device iphone`.

```sh
multimodal run kokoro "Hello from my iPhone." --device iphone -o hello.wav
multimodal run whisper-turbo hello.wav --device iphone -o hello.txt
```

On the first run, multimodal does the following:

1. Downloads the runner app and plumesign, then asks for your Apple ID, password and the six-digit code from your Apple device. Apple keeps the sign-in in `~/.config/PlumeImpactor`, or `%APPDATA%\PlumeImpactor` on Windows. Your password goes only to Apple.
2. Signs and installs the runner app. On the iPhone, open **Settings > General > VPN & Device Management**, tap your Apple ID and tap **Trust**.
3. Turns on Developer Mode if it is off. The iPhone restarts. Tap **Turn On**, enter the passcode and run the command again.
4. Copies the model weights to the app. Later runs reuse them.

An app signed with a free Apple ID runs for 7 days. multimodal signs it again when needed, so you may be asked for the code again.

## Other commands

The other commands also accept `--device iphone`.

```sh
multimodal pull qwen3-asr --device iphone      # download, then copy to the iPhone
multimodal list --device iphone                # models on the iPhone
multimodal rm qwen3-asr --device iphone        # delete from the iPhone
multimodal serve --device iphone --port 8080   # the OpenAI-compatible server runs on the computer, models run on the iPhone
```

- `serve --device iphone` keeps one model loaded on the iPhone. A request for another model replaces it.
- Use `--device iphone:UDID` when several iPhones are connected.

## Memory limit

iOS limits how much memory one app may use, below the iPhone's total memory. A model that needs more stops with an out-of-memory error (exit code 4). The error names the model's size, the app's limit and smaller precisions to try.

MOSS-Image SFT uses Metal in `q4_k` and reads weights in parts. [Tested size and timing](../benchmarks/moss-image-sft.md)

## Settings

| Variable | Use |
|---|---|
| `MULTIMODAL_APPLE_ID` | Apple ID email, so multimodal asks only for the password |
| `MULTIMODAL_IPHONE_SIGN=never` | Never sign or install. Use this when you install the runner app yourself |
| `MULTIMODAL_IPHONE_APP` | Path to your own runner `.ipa`, with the `.json` of the same name beside it |
| `MULTIMODAL_GO_IOS`, `MULTIMODAL_PLUMESIGN` | Paths to your own go-ios and plumesign executables |
| `MULTIMODAL_IPHONE_TOOLS=go-ios` | On macOS, use go-ios instead of Xcode |

## Build the runner app

The CLI downloads the release runner app on first use. For a custom app, follow [Build from source](../build.md#iphone), then set `MULTIMODAL_IPHONE_APP` to the resulting IPA.

```sh
export MULTIMODAL_IPHONE_APP="$PWD/dist/multimodal-local-ios-arm64.ipa"
```

## Benchmark app without the CLI

The benchmark route runs one model in a standalone app and writes JSONL results.

### Requirements

- A Mac with full Xcode, CMake 3.28+, Ninja, Python 3.11+ and FFmpeg.
- An arm64 iPhone running iOS 17 or later, paired with the Mac, with Developer Mode on. [Apple device setup](https://developer.apple.com/documentation/xcode/running-your-app-on-simulated-or-physical-devices)
- A development signing identity and provisioning profile.

### Install

The following example builds and runs Whisper on Metal. The build script lists other model routes in its header.

```sh
export DEVELOPER_DIR=/Applications/Xcode.app/Contents/Developer
ios_build="$PWD/build/ios-whisper"
ios_run="$PWD/run/ios-whisper"
ios_tag=whisper-sample
IOS_SDK="$(xcrun --sdk iphoneos --show-sdk-path)" JOBS=2 \
  bash packaging/ios/build_ios.sh whisper "$ios_build"
python3 tools/get_model.py whisper --backend metal
mkdir -p "$ios_run/packs"
cp packs/whisper/metal/whisper-large-v3-turbo-f16.gguf "$ios_run/packs/"
cat > "$ios_run/configs.jsonl" <<'JSON'
{"model":"whisper-turbo","device":"metal","task":"asr","fixtures":"fixtures/asr","pack":"packs/whisper-large-v3-turbo-f16.gguf","language":"en","tag":"whisper-sample","options":{"threads":4,"beam_size":1,"flash_attention":true}}
JSON
mkdir -p "$ios_run/fixtures/asr"
cp config/lanes.json "$ios_run/"
if [ -z "${ios_input:-}" ]; then
  ios_input="$ios_run/input.wav"
  curl -fL https://raw.githubusercontent.com/ggml-org/whisper.cpp/d2c6f05a46dacf663e357bcf0ed40f542a72825d/samples/jfk.wav -o "$ios_input"
fi
ffmpeg -y -i "$ios_input" -ar 16000 -ac 1 -f s16le "$ios_run/fixtures/asr/input.s16le"
printf 'input\tinput.s16le\n' > "$ios_run/fixtures/asr/measured.tsv"
cp "$ios_run/fixtures/asr/measured.tsv" "$ios_run/fixtures/asr/warmup.tsv"
```


### Run

Set three variables first:

| Variable | Value |
|---|---|
| `device` | From `xcrun devicectl list devices` |
| `identity` | From `security find-identity -v -p codesigning` |
| `profile` | Path to your development provisioning profile. Use one with an explicit App ID that includes your iPhone |

```sh
app="$ios_build/Payload/MMBench.app"
cp "$profile" "$app/embedded.mobileprovision"
security cms -D -i "$profile" -o "$ios_build/profile.plist"
app_identifier="$(/usr/libexec/PlistBuddy -c 'Print :Entitlements:application-identifier' "$ios_build/profile.plist")"
app_id="${app_identifier#*.}"
/usr/libexec/PlistBuddy -c "Set :CFBundleIdentifier $app_id" "$app/Info.plist"
python3 - "$ios_build" <<'PY'
import plistlib
from pathlib import Path
import sys

build = Path(sys.argv[1])
entitlements = plistlib.loads((build / "profile.plist").read_bytes())["Entitlements"]
keys = ("application-identifier", "com.apple.developer.team-identifier", "get-task-allow")
(build / "entitlements.plist").write_bytes(plistlib.dumps({key: entitlements[key] for key in keys}))
PY
codesign --force --sign "$identity" --entitlements "$ios_build/entitlements.plist" "$app"
xcrun devicectl device install app --device "$device" "$app"
xcrun devicectl device copy to --device "$device" --domain-type appDataContainer \
  --domain-identifier "$app_id" --source "$ios_run" --destination Documents/mmb
xcrun devicectl device process launch --device "$device" --terminate-existing --console "$app_id"
```

After the app finishes, copy the result. The output JSONL contains the transcript.

```sh
xcrun devicectl device copy from --device "$device" --domain-type appDataContainer \
  --domain-identifier "$app_id" --source "Documents/mmb/out/$ios_tag.jsonl" \
  --destination "$PWD/$ios_tag.jsonl"
cat "$ios_tag.jsonl"
```

## Models

The runner app includes these frameworks. Use the benchmark route to build a standalone benchmark app for a model.

| Runner framework | Models | Benchmark route |
|---|---|---|
| `turbo`, `ggml-tts`, `kokoro` | Chatterbox Turbo, BreezeTTS 2 and Kokoro | `ggml-tts` |
| `qwen-tts` | Qwen3-TTS Base and CustomVoice | `qwen-native`, `ggml-tts` |
| `cohere-asr` | Cohere Transcribe 2.0 and Nano, Nemotron 3.5 ASR, AST AudioSet, Moonshine Streaming, Nemotron 3 Diarization, pyannote Community-1, WeSpeaker ResNet34-LM, Qwen3-ForcedAligner | — |
| `gguf-asr` | Qwen3-ASR, Parakeet TDT and Parakeet Ultra | `speech` |
| `whisper` | Whisper base, small, large-v3 and large-v3-turbo | `whisper` |
| `indic` | IndicConformer 600M | `indic` |
| `kitten-asr` | KittenASR Tiny, Small Enhanced and Medium Enhanced | `kitten-asr` |
| `kitten2` | KittenTTS 2 GGUF (`ternary`) | — |
| `tinyasr` | TinyASR | — |
| `image` | [Real-ESRGAN](../models/real-esrgan.md) | — |
| `video` | Wan2.2 TI2V-5B | `wan` |

[Wan2.2 T2V A14B](../models/wan22-a14b.md) is unsupported. Its 5.6 GiB Q8_0 text encoder could not be mapped on the tested iPhone 17 Pro.

## Benchmarks

Time to finish one request. Peak memory, real-time users and how we measured are on the [benchmark page](../benchmarks.md).

| Model | Device | Setup | Engine | Time to finish |
|---|---|---|---|---|
| Kokoro | iPhone 17 Pro | 32-bit | Multimodal.cpp<br>audio.cpp | **1.03 s**<br>1.12 s |
| Chatterbox Turbo | iPhone 17 Pro | 8-bit | Multimodal.cpp<br>audio.cpp | **973 ms**<br>1.71 s |
| Qwen3-TTS Base | iPhone 17 Pro | 8-bit | Multimodal.cpp<br>audio.cpp | **1.53 s**<br>2.18 s |
| Qwen3-TTS CustomVoice | iPhone 17 Pro | 8-bit | Multimodal.cpp<br>audio.cpp | 4.27 s<br>4.31 s |
| Qwen3-TTS 1.7B Base | iPhone 17 Pro | 8-bit | Multimodal.cpp<br>audio.cpp | 5.69 s<br>– |
| Qwen3-TTS 1.7B VoiceDesign | iPhone 17 Pro | 8-bit | Multimodal.cpp<br>audio.cpp | 6.40 s<br>– |
| Sano | iPhone 17 Pro | 32-bit | Multimodal.cpp<br>audio.cpp | **70.8 ms**<br>112 ms |
| OmniVoice | iPhone 17 Pro | 8-bit | Multimodal.cpp<br>audio.cpp | 10.6 s<br>10.6 s |
| Whisper large-v3-turbo | iPhone 17 Pro | 16-bit | Multimodal.cpp<br>audio.cpp | **1.07 s**<br>1.13 s |
| Qwen3-ASR 0.6B | iPhone 17 Pro | 16-bit | Multimodal.cpp<br>audio.cpp | **1.20 s**<br>1.66 s |
| Parakeet TDT 0.6B v3 | iPhone 17 Pro | 32-bit | Multimodal.cpp<br>audio.cpp | 166 ms<br>169 ms |
| Parakeet TDT 0.6B v3 | iPhone 17 Pro Max | 32-bit | Multimodal.cpp<br>audio.cpp | **164 ms**<br>182 ms |
| Nemotron 3.5 ASR | iPhone 17 Pro | 32-bit | Multimodal.cpp<br>audio.cpp | **378 ms**<br>436 ms |
| Nemotron 3.5 ASR | iPhone 17 Pro | 16-bit, F16 | Multimodal.cpp<br>audio.cpp | 321 ms<br>**305 ms** |
| Nemotron 3.5 ASR | iPhone 17 Pro | 16-bit, BF16 | Multimodal.cpp<br>audio.cpp | 340 ms<br>**316 ms** |
| Nemotron 3.5 ASR | iPhone 17 Pro | 8-bit | Multimodal.cpp<br>audio.cpp | 341 ms<br>**315 ms** |
| IndicConformer 600M | iPhone 17 Pro | 16-bit | Multimodal.cpp<br>IndicConformer.cpp | **116 ms**<br>195 ms |
| Cohere Transcribe 2.0 | iPhone 17 Pro | 8-bit | Multimodal.cpp<br>audio.cpp | **728 ms**<br>890 ms |
| Cohere Transcribe 2.0 Nano | iPhone 17 Pro | 8-bit | Multimodal.cpp<br>audio.cpp | **319 ms**<br>378 ms |
| Moonshine Streaming Tiny | iPhone 17 Pro | 32-bit | Multimodal.cpp<br>audio.cpp | **195 ms**<br>223 ms |
| Moonshine Streaming Tiny | iPhone 17 Pro | 16-bit, F16 | Multimodal.cpp<br>audio.cpp | **162 ms**<br>179 ms |
| Moonshine Streaming Tiny | iPhone 17 Pro | 8-bit | Multimodal.cpp<br>audio.cpp<br>Original ONNX app | **149 ms**<br>165 ms<br>502 ms |
| Moonshine Streaming Small | iPhone 17 Pro | 32-bit | Multimodal.cpp<br>audio.cpp | **447 ms**<br>506 ms |
| Moonshine Streaming Small | iPhone 17 Pro | 16-bit, F16 | Multimodal.cpp<br>audio.cpp | **315 ms**<br>370 ms |
| Moonshine Streaming Small | iPhone 17 Pro | 8-bit | Multimodal.cpp<br>audio.cpp<br>Original ONNX app | **257 ms**<br>310 ms<br>1.54 s |
| Moonshine Streaming Medium | iPhone 17 Pro | 32-bit | Multimodal.cpp<br>audio.cpp | **781 ms**<br>875 ms |
| Moonshine Streaming Medium | iPhone 17 Pro | 16-bit, F16 | Multimodal.cpp<br>audio.cpp | **512 ms**<br>593 ms |
| Moonshine Streaming Medium | iPhone 17 Pro | 8-bit | Multimodal.cpp<br>audio.cpp<br>Original ONNX app | **394 ms**<br>469 ms<br>2.91 s |
| AST AudioSet | iPhone 17 Pro | 32-bit | Multimodal.cpp<br>audio.cpp<br>Original ONNX app | **130 ms**<br>172 ms<br>1.27 s |
| AST AudioSet | iPhone 17 Pro | 16-bit, F16 | Multimodal.cpp<br>audio.cpp<br>Original ONNX app | 127 ms<br>171 ms<br>**89.9 ms** |
| AST AudioSet | iPhone 17 Pro | 16-bit, BF16 | Multimodal.cpp<br>audio.cpp | **158 ms**<br>198 ms |
| AST AudioSet | iPhone 17 Pro | 8-bit | Multimodal.cpp<br>audio.cpp | **129 ms**<br>174 ms |
| WeSpeaker ResNet34-LM | iPhone 17 Pro | 32-bit | Multimodal.cpp<br>audio.cpp<br>ONNX Runtime | **102 ms**<br>425 ms<br>988 ms |
| Nemotron 3 Diarization | iPhone 17 Pro | 60 s, 32-bit | Multimodal.cpp<br>audio.cpp | **187 ms**<br>348 ms |
| Nemotron 3 Diarization | iPhone 17 Pro | 60 s, 16-bit, F16 | Multimodal.cpp<br>audio.cpp | **170 ms**<br>345 ms |
| Nemotron 3 Diarization | iPhone 17 Pro | 60 s, 16-bit, BF16 | Multimodal.cpp<br>audio.cpp | **191 ms**<br>364 ms |
| Nemotron 3 Diarization | iPhone 17 Pro | 60 s, 8-bit | Multimodal.cpp<br>audio.cpp | **176 ms**<br>347 ms |
| Wan2.2 TI2V-5B | iPhone 17 Pro | tiny test clip, 4-bit | Multimodal.cpp<br>stable-⁠diffusion.cpp | **104 s**<br>549 s |

## KittenTTS 2 streaming

`kitten-tts-2-gguf:ternary` streams faster than real time on an iPhone 17 Pro. An iPhone 15 falls behind as it warms up, so playback pauses. Making 10 seconds of speech with a running `multimodal serve --device iphone`:

| | iPhone 17 Pro | iPhone 15 |
|---|---|---|
| Time to first audio | 0.3 s | 0.6 to 0.7 s |
| Time to finish | 3.6 s, 4.7 s once warm | 9 to 10 s |
