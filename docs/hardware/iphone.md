# iPhone

The `multimodal` command on Linux, Windows or macOS runs models on an iPhone connected with a USB cable. The model runs in the Multimodal runner app on the phone. Prompts, input files and outputs stay on the computer, so every command works as it does on the computer.

You need an iPhone with iOS 17.4 or later, a cable and an Apple ID. A free Apple ID works.

- Linux: install `usbmuxd`, for example `sudo apt install usbmuxd`.
- Windows: install Apple Devices from the Microsoft Store, or iTunes.
- macOS: nothing else. With Xcode installed, multimodal uses `xcrun devicectl` and also supports iOS 17.0 to 17.3.

Connect the iPhone, unlock it and tap **Trust**. Then run a model with `--device iphone`.

```sh
multimodal run kokoro "Hello from my iPhone." --device iphone -o hello.wav
multimodal run whisper-turbo hello.wav --device iphone -o hello.txt
```

On the first run, multimodal does the following:

1. Downloads plumesign and asks for your Apple ID, password and the six-digit code from your Apple device. Apple keeps the sign-in in `~/.config/PlumeImpactor`, or `%APPDATA%\PlumeImpactor` on Windows. Your password goes only to Apple.
2. Signs and installs the runner app. On the iPhone, open **Settings > General > VPN & Device Management**, tap your Apple ID and tap **Trust**.
3. Turns on Developer Mode if it is off. The iPhone restarts. Tap **Turn On**, enter the passcode and run the command again.
4. Copies the model weights to the app. Later runs reuse them.

An app signed with a free Apple ID runs for 7 days. multimodal signs it again when needed, so you may be asked for the code again.

The other commands also accept `--device iphone`.

```sh
multimodal pull qwen3-asr --device iphone      # download, then copy to the iPhone
multimodal list --device iphone                # models on the iPhone
multimodal rm qwen3-asr --device iphone        # delete from the iPhone
multimodal serve --device iphone --port 8080   # the OpenAI-compatible server runs on the computer, models run on the iPhone
```

`serve --device iphone` keeps one model loaded on the iPhone. A request for another model replaces it.

iOS limits how much memory one app may use, below the iPhone's total memory. A model that needs more stops with an out-of-memory error (exit code 4) that names the model's size, the app's limit and smaller precisions to try. Use `--device iphone:UDID` when several iPhones are connected.

| Variable | Use |
|---|---|
| `MULTIMODAL_APPLE_ID` | Apple ID email, so multimodal asks only for the password |
| `MULTIMODAL_IPHONE_SIGN=never` | Never sign or install. Use this when you install the runner app yourself |
| `MULTIMODAL_IPHONE_APP` | Path to your own `MultimodalRunner.ipa`, with `MultimodalRunner.json` beside it |
| `MULTIMODAL_GO_IOS`, `MULTIMODAL_PLUMESIGN` | Paths to your own go-ios and plumesign executables |
| `MULTIMODAL_IPHONE_TOOLS=go-ios` | On macOS, use go-ios instead of Xcode |

## Build the runner app

The archives include the runner app. To build it yourself, use Linux with LLVM 19 and lld, or a Mac with Xcode. You also need CMake 3.28+, Ninja, an iPhoneOS SDK, and header-only Boost and nlohmann/json. Each runner becomes a framework in one app. The header of `packaging/ios/build_ios.sh` lists the runners.

```sh
IOS_SDK="$(xcrun --sdk iphoneos --show-sdk-path)" \
  bash packaging/ios/build_ios.sh app build/ios-app kokoro whisper
export MULTIMODAL_IPHONE_APP="$PWD/build/ios-app/MultimodalRunner.ipa"
```

## Cohere Transcribe 2.0

Cohere Transcribe 2.0 support on iPhone is experimental. The runner app in the archives does not include it yet. On a Mac with Xcode, run the build commands of the [Cohere source setup](../build.md#cohere-transcribe) for Apple silicon, through its `export` line. Then build a runner app with the `cohere-asr` runner in the same shell. Source builds also need go-ios.

```sh
brew install bash boost nlohmann-json
IOS_SDK="$(xcrun --sdk iphoneos --show-sdk-path)" IOS_BOOST_INCLUDE="$(brew --prefix boost)/include" \
  IOS_JSON_INCLUDE="$(brew --prefix nlohmann-json)/include" \
  "$(brew --prefix)/bin/bash" packaging/ios/build_ios.sh app build/ios-cohere cohere-asr
curl -fL https://github.com/danielpaulus/go-ios/releases/download/v1.3.2/go-ios-mac.zip -o build/go-ios-mac.zip
unzip -o build/go-ios-mac.zip ios -d build/go-ios
export MULTIMODAL_IPHONE_APP="$PWD/build/ios-cohere/MultimodalRunner.ipa" MULTIMODAL_GO_IOS="$PWD/build/go-ios/ios"
curl -fsSL https://raw.githubusercontent.com/ggml-org/whisper.cpp/d2c6f05a46dacf663e357bcf0ed40f542a72825d/samples/jfk.wav -o speech.wav
multimodal run cohere-transcribe-2.0-nano:q4_k speech.wav --device iphone
```

Cohere Transcribe runs on the iPhone's GPU with Metal. Use Nano, or the `q8_0` or `q4_k` pack of either model. The 4.3 GB `bf16` pack of `cohere-transcribe-2.0` does not fit the default app memory limit, about 3.3 GB on an iPhone 17 Pro.

## Benchmark app without the CLI

The benchmark route runs one model in a standalone app and writes JSONL results. It needs a Mac with Xcode and a development provisioning profile.

### What you need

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

Set `device` from `xcrun devicectl list devices` and `identity` from `security find-identity -v -p codesigning`. Set `profile` to the path to your development provisioning profile. Use a profile with an explicit App ID that includes your iPhone.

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

`packaging/ios/build_ios.sh` builds one app per route.

| Route | Models |
|---|---|
| `ggml-tts` | Chatterbox Turbo, Qwen3-TTS, BreezeTTS 2 and Kokoro |
| `qwen-native` | Qwen3-TTS Base and CustomVoice |
| `speech` | Qwen3-ASR and Parakeet TDT |
| `whisper` | Whisper large-v3-turbo |
| `indic` | IndicConformer 600M |
| `kitten-asr` | KittenASR Tiny, Small Enhanced and Medium Enhanced |
| `wan` | Wan2.2 TI2V-5B |

## Benchmarks

Buffered p95 latency at concurrency 1, copied from the [benchmark table](../benchmarks.md). Bold marks the fastest engine in each row.

| Model | Hardware | Multimodal.cpp | Baselines |
|---|---|---|---|
| Kokoro | iPhone 17 Pro · Metal | **1,636.0 ms** (shared runtime) | audio.cpp (shared runtime) 1,750.1 ms |
| Chatterbox Turbo | iPhone 17 Pro · Metal | **872.0 ms** (shared runtime, Q8_0) | audio.cpp (shared runtime, Q8_0) 1,663.4 ms |
| Qwen3-TTS Base | iPhone 17 Pro · Metal | **1,533.2 ms** | audio.cpp 2,183.4 ms |
| Whisper large-v3-turbo | iPhone 17 Pro · Metal | **1,074.4 ms** | audio.cpp 1,131.0 ms |
| IndicConformer 600M | iPhone 17 Pro · Metal | **116.1 ms** | IndicConformer.cpp 194.5 ms |
| Parakeet TDT 0.6B v3 | iPhone 17 Pro · Metal | **165.2 ms** | audio.cpp 168.5 ms |
| Wan2.2 TI2V-5B | iPhone 17 Pro · Metal | **104,343 ms** T2V (Q4, deployment, broken quality ×) | stable-diffusion.cpp (Q4, deployment, broken quality ×) 548,745 ms T2V |

× Every Wan2.2 clip from both engines failed the visual fixture. Text placement, VAE tiling and arithmetic were not matched.

Rows labelled `iPhone 17 Pro` in the [benchmark table](../benchmarks.md) cover memory and sustained load as well.
