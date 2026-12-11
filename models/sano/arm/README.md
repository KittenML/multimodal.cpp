# models/sano/arm — the Sano ARM backend (`arm-sano`)

GPL build only (`MM_GPL=ON`: Sano weights GPL-3.0; eSpeak-ng dlopen'ed in process). The Android build is for testing.

## What is here
- `backend.cmake`: included by the shared `models/sano/CMakeLists.txt` (`the shared plugin layout`). Builds in
  CPU-only NEON builds (the `android-arm64` preset, Linux arm64); `-DMM_SANO_ARM_CHECK=ON` also builds it on x86-64
  with the AVX2 kernels for cross-ISA checks. Adds `instance.cc` to `mm_model_sano`, links the shared Sano CPU
  engine (`../src`, target `mm_sano_cpu_engine`, NEON kernels in `../src/kernels_neon.cpp`).
- `instance.cc`: `vc::sano::load_arm` (lanes.json backend `arm-sano`). Buffered (tiled) and streamed (exact units,
  same bytes) TTS, pcm/wav/f32, cancellation, deadlines, admission, metrics. Options in the file header.
- `phone_engine.{h,cpp}`: the load path (GGUF mmap, eSpeak set-up in parallel with the weights, pre-packed weights)
  and the in-order PCM sink.
- `tools/sano_abi_cli.cc`: the plugin through the C ABI only (fixtures, PCM, timing, `--stream`, `--cancel-after`,
  `--loop-seconds`). `sano_phone_cli.cpp`: in-process engine probe (`--bench`, `--profile`, load parts,
  `--write-packed OUT.gguf`).
- `tools/golden_check.sh` + `tests/`: 13 phone fixtures through `multimodal.h`, SHA-256 vs `tests/golden-avx2.sha256`.
  `tools/fetch_pack.sh DIR`: weights + config (HF ampixa/sanoTTS@4a8194aa) + eSpeak-ng (espeakng-loader 0.2.4).
- `android/`: the Android comparison app (one fresh app process per round): arms `aar` (this plugin through the
  Multimodal.cpp Android AAR — the production path), `aarstream`, `audiocpp` (audio.cpp 44ec8089, JNI adapter),
  `audiocpphead`, `ort` (ONNX Runtime Android), `vendor` (Ampixa MIT C runtime), `multimodal` (earlier implementation direct JNI).

## Golden check (any x86-64 Linux build host)
```
bash models/sano/arm/tools/fetch_pack.sh /tmp/sano-pack
cmake -S . -B build/arm-check -G Ninja -DCMAKE_BUILD_TYPE=Release -DMM_GPU=OFF -DMM_CPU_ISA=AVX2 \
  -DMM_MODELS="stub;sano" -DMM_GPL=ON -DMM_BUILD_TESTS=OFF -DMM_SANO_ARM_CHECK=ON
cmake --build build/arm-check --target multimodal_core sano-abi-cli
bash models/sano/arm/tools/golden_check.sh build/arm-check /tmp/sano-pack avx2     # SANO_ARM_GOLDEN PASS 13/13
```
## Android build (build host with NDK r27d)
```
ANDROID_NDK=/path/android-ndk-r27d cmake -S . -B build/android-arm64 --preset android-arm64 -DMM_MODELS="stub;sano" -DMM_GPL=ON
cmake --build build/android-arm64
```
See the [Android build guide](../../../docs/android-ios.md) for AAR packaging.
