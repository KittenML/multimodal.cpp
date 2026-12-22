#!/usr/bin/env bash
# Builds the Multimodal.cpp Android AAR (arm64-v8a) from a finished Android build.
#   BUILD=build/android OUT=dist bash packaging/android/build_aar.sh
# Contents: classes.jar (com.kittenml.multimodal.{Engine,Model,AudioCallback,MultimodalException}),
#   arm64-v8a libraries, model registry, manifest and ProGuard rules.
# libmultimodal's SONAME is set to libmultimodal.so (Android extracts lib*.so only).
set -euo pipefail
SRC=$(cd "$(dirname "$0")/../.." && pwd)
NDK=${ANDROID_NDK:?set ANDROID_NDK}
BUILD=${BUILD:-$SRC/build/android}
OUT=${OUT:-$SRC/dist}
VER=${VER:-0.1.3}
TC=$NDK/toolchains/llvm/prebuilt/linux-x86_64/bin
mkdir -p "$OUT"
OUT=$(cd "$OUT" && pwd)
W=$(mktemp -d "$OUT/.aar-stage-XXXXXX")
trap 'rm -rf -- "$W"' EXIT
mkdir -p "$W/jni/arm64-v8a" "$W/classes" "$W/assets/multimodal"
cp "$SRC/config/lanes.json" "$W/assets/multimodal/lanes.json"
cp "$SRC/LICENSE" "$SRC/NOTICE" "$W/assets/multimodal/"
PACKAGED_MODELS=$(sed -n 's/^MM_MODELS:STRING=//p' "$BUILD/CMakeCache.txt")
if [[ ";$PACKAGED_MODELS;" == *';whisper;'* ]]; then
  WHISPER_SDK=$(sed -n 's/^MM_WHISPER_CPP_ROOT:PATH=//p' "$BUILD/CMakeCache.txt")
  if [[ -n "$WHISPER_SDK" ]]; then
    cp "$WHISPER_SDK/LICENSE" "$W/assets/multimodal/LICENSE.whisper.cpp"
  fi
fi
if [[ ";$PACKAGED_MODELS;" == *';turbo;'* ]]; then
  TURBO_SIMDE=$(sed -n 's/^MM_TURBO_SIMDE_ROOT:PATH=//p' "$BUILD/CMakeCache.txt")
  if [[ -n "$TURBO_SIMDE" ]]; then
    cp "$TURBO_SIMDE/COPYING" "$W/assets/multimodal/LICENSE.simde"
  fi
fi
if grep -qx 'MM_GPL:BOOL=ON' "$BUILD/CMakeCache.txt"; then
  cp "$SRC/subbackends/tts08/licenses/GPL-3.0.txt" "$W/assets/multimodal/"
  cp "$SRC/models/sano/NOTICE" "$W/assets/multimodal/NOTICE.sano"
fi
LIB=$BUILD/lib/libmultimodal.so
[[ -f "$LIB" ]] || { echo "libmultimodal.so not found at $LIB"; exit 1; }
cp "$LIB" "$W/jni/arm64-v8a/libmultimodal.so"
patchelf --set-soname libmultimodal.so "$W/jni/arm64-v8a/libmultimodal.so"
RUNTIME_LINK=()
CORE_NEEDED=$(patchelf --print-needed "$LIB")
if grep -Fxq 'libkasr.so' <<< "$CORE_NEEDED"; then
  KITTEN_ASR_SDK=$(sed -n 's/^MM_KITTEN_ASR_ROOT:PATH=//p' "$BUILD/CMakeCache.txt")
  cp "$KITTEN_ASR_SDK/lib/libkasr.so" "$W/jni/arm64-v8a/"
  mkdir -p "$W/assets/multimodal/kitten-asr"
  cp "$KITTEN_ASR_SDK/share/licenses/kitten-asr/"* "$W/assets/multimodal/kitten-asr/"
  RUNTIME_LINK+=(-Wl,-rpath-link,"$W/jni/arm64-v8a")
fi
if grep -Fxq 'libkitten_tq2_cpu.so' <<< "$CORE_NEEDED"; then
  KT2_SDK=$(sed -n 's/^MM_KT2CPU_ROOT:PATH=//p' "$BUILD/CMakeCache.txt")
  KT2_ORT=$(sed -n 's/^MM_KT2_ANDROID_ORT_ROOT:PATH=//p' "$BUILD/CMakeCache.txt")
  cp "$KT2_SDK/lib/libkitten_tq2_cpu.so" "$KT2_ORT/lib/libonnxruntime.so" "$W/jni/arm64-v8a/"
  cp "$KT2_SDK/share/NOTICE.llama" "$KT2_SDK/share/LICENSE.kitten-text-processing" \
    "$KT2_SDK/share/LICENSE.sacremoses" "$W/assets/multimodal/"
  cp "$KT2_ORT/LICENSE" "$W/assets/multimodal/LICENSE.onnxruntime"
  cp "$KT2_ORT/ThirdPartyNotices.txt" "$W/assets/multimodal/NOTICE.onnxruntime"
  RUNTIME_LINK+=(-Wl,-rpath-link,"$W/jni/arm64-v8a")
fi
SPEECH_NEEDED=$(grep -E '^libspeech\.so(\.[0-9.]+)?$' <<< "$CORE_NEEDED" || true)
if [[ -n "$SPEECH_NEEDED" ]]; then
  SPEECH_SDK=$(sed -n 's/^MM_SPEECH_CPP_ROOT:PATH=//p' "$BUILD/CMakeCache.txt")
  SPEECH_LIB=$(sed -n 's/^MM_SPEECH_CPP_LIBRARY:FILEPATH=//p' "$BUILD/CMakeCache.txt")
  [[ -f "$SPEECH_LIB" ]] || { echo 'Android libspeech.so not found in the configured SDK' >&2; exit 1; }
  SPEECH_DEPENDENCIES=$(patchelf --print-needed "$SPEECH_LIB")
  if grep -qE '^libggml.*\.so' <<< "$SPEECH_DEPENDENCIES"; then
    echo 'The Android Speech.cpp SDK requires GGML linked into libspeech.so' >&2
    exit 1
  fi
  cp "$SPEECH_LIB" "$W/jni/arm64-v8a/libspeech.so"
  cp "$SPEECH_SDK/LICENSE" "$W/assets/multimodal/LICENSE.speech.cpp"
  patchelf --set-soname libspeech.so "$W/jni/arm64-v8a/libspeech.so"
  patchelf --replace-needed "$SPEECH_NEEDED" libspeech.so "$W/jni/arm64-v8a/libmultimodal.so"
  RUNTIME_LINK+=(-Wl,-rpath-link,"$W/jni/arm64-v8a")
  CORE_NEEDED+=$'\n'$SPEECH_DEPENDENCIES
fi
if grep -Fxq 'libonnxruntime.so' <<< "$CORE_NEEDED"; then
  ORT_ROOT=$(sed -n 's/^MM_VIENEU_ORT_DIR:PATH=//p' "$BUILD/CMakeCache.txt")
  if [[ -z "$ORT_ROOT" ]]; then
    ORT_ROOT=$(sed -n 's/^MM_KITTEN_ORT_ROOT:PATH=//p' "$BUILD/CMakeCache.txt")
  fi
  ORT_LIB_DIR=
  for dir in "$ORT_ROOT/lib" "$ORT_ROOT/jni/arm64-v8a"; do
    if [[ -f "$dir/libonnxruntime.so" ]]; then
      ORT_LIB_DIR=$dir
    fi
  done
  [[ -n "$ORT_LIB_DIR" ]] || { echo 'libonnxruntime.so not found in the configured ONNX Runtime SDK' >&2; exit 1; }
  RUNTIME_LINK+=(-Wl,-rpath-link,"$ORT_LIB_DIR")
fi
GGML_TTS_NEEDED=$(grep -E '^libaudiocpp\.so(\.[0-9.]+)?$' <<< "$CORE_NEEDED" || true)
if [[ -n "$GGML_TTS_NEEDED" ]]; then
  GGML_TTS_SDK=$(sed -n 's/^MM_GGML_TTS_SDK:PATH=//p' "$BUILD/CMakeCache.txt")
  GGML_TTS_LIB=$(sed -n 's/^MM_GGML_TTS_LIBRARY:FILEPATH=//p' "$BUILD/CMakeCache.txt")
  [[ -f "$GGML_TTS_LIB" ]] || { echo 'Android libaudiocpp.so not found in the configured SDK' >&2; exit 1; }
  cp "$GGML_TTS_LIB" "$W/jni/arm64-v8a/libaudiocpp.so"
  cp "$GGML_TTS_SDK/LICENSE" "$W/assets/multimodal/LICENSE.audiocpp"
  patchelf --set-soname libaudiocpp.so "$W/jni/arm64-v8a/libaudiocpp.so"
  "$TC/llvm-strip" --strip-unneeded "$W/jni/arm64-v8a/libaudiocpp.so"
  patchelf --replace-needed "$GGML_TTS_NEEDED" libaudiocpp.so "$W/jni/arm64-v8a/libmultimodal.so"
  RUNTIME_LINK+=(-Wl,-rpath-link,"$W/jni/arm64-v8a")
  CORE_NEEDED+=$'\n'$(patchelf --print-needed "$GGML_TTS_LIB")
fi
QWEN_NATIVE_NEEDED=$(grep -E '^libqwen\.so(\.[0-9.]+)?$' <<< "$CORE_NEEDED" || true)
if [[ -n "$QWEN_NATIVE_NEEDED" ]]; then
  QWEN_NATIVE_SDK=$(sed -n 's/^MM_QWEN_NATIVE_SDK:PATH=//p' "$BUILD/CMakeCache.txt")
  QWEN_NATIVE_LIB=$(sed -n 's/^MM_QWEN_NATIVE_LIBRARY:FILEPATH=//p' "$BUILD/CMakeCache.txt")
  [[ -f "$QWEN_NATIVE_LIB" ]] || { echo 'Android libqwen.so not found in the configured SDK' >&2; exit 1; }
  if patchelf --print-needed "$QWEN_NATIVE_LIB" | grep -E '^libggml.*\.so'; then
    echo 'The Android Qwen3-TTS SDK requires GGML linked into libqwen.so' >&2
    exit 1
  fi
  cp "$QWEN_NATIVE_LIB" "$W/jni/arm64-v8a/libqwen.so"
  mkdir -p "$W/assets/multimodal/qwen-native"
  cp "$QWEN_NATIVE_SDK/share/licenses/qwen-native/"* "$W/assets/multimodal/qwen-native/"
  patchelf --set-soname libqwen.so "$W/jni/arm64-v8a/libqwen.so"
  "$TC/llvm-strip" --strip-unneeded "$W/jni/arm64-v8a/libqwen.so"
  patchelf --replace-needed "$QWEN_NATIVE_NEEDED" libqwen.so "$W/jni/arm64-v8a/libmultimodal.so"
  RUNTIME_LINK+=(-Wl,-rpath-link,"$W/jni/arm64-v8a")
  CORE_NEEDED+=$'\n'$(patchelf --print-needed "$QWEN_NATIVE_LIB")
fi
if grep -Fxq 'libomp.so' <<< "$CORE_NEEDED"; then
  OMP_LIB=$("$TC/aarch64-linux-android24-clang++" --print-file-name=libomp.so)
  [[ -f "$OMP_LIB" ]] || { echo 'libomp.so not found in the Android NDK' >&2; exit 1; }
  cp "$OMP_LIB" "$W/jni/arm64-v8a/libomp.so"
  cp "$NDK/NOTICE.toolchain" "$W/assets/multimodal/NOTICE.android-ndk-toolchain"
  RUNTIME_LINK+=(-Wl,-rpath-link,"$W/jni/arm64-v8a")
fi
if grep -Fxq 'libc++_shared.so' <<< "$CORE_NEEDED"; then
  CPP_LIB=$NDK/toolchains/llvm/prebuilt/linux-x86_64/sysroot/usr/lib/aarch64-linux-android/libc++_shared.so
  [[ -f "$CPP_LIB" ]] || { echo 'libc++_shared.so not found in the Android NDK' >&2; exit 1; }
  cp "$CPP_LIB" "$W/jni/arm64-v8a/"
  cp "$NDK/NOTICE.toolchain" "$W/assets/multimodal/NOTICE.android-ndk-toolchain"
  RUNTIME_LINK+=(-Wl,-rpath-link,"$W/jni/arm64-v8a")
fi
"$TC/aarch64-linux-android24-clang++" -std=c++17 -O2 -fPIC -shared -I"$SRC/core/include" \
  "$SRC/packaging/android/jni/multimodal_jni.cc" -L"$W/jni/arm64-v8a" -lmultimodal -static-libstdc++ -llog \
  "${RUNTIME_LINK[@]}" -Wl,-z,max-page-size=16384 -Wl,--no-undefined -o "$W/jni/arm64-v8a/libmultimodal_jni.so"
"$TC/llvm-strip" --strip-unneeded "$W/jni/arm64-v8a/libmultimodal_jni.so"
javac --release 8 -d "$W/classes" "$SRC"/packaging/android/src/main/java/com/kittenml/multimodal/*.java
(cd "$W/classes" && jar cf ../classes.jar .)
cat > "$W/AndroidManifest.xml" <<'XML'
<?xml version="1.0" encoding="utf-8"?>
<manifest xmlns:android="http://schemas.android.com/apk/res/android" package="com.kittenml.multimodal">
  <uses-sdk android:minSdkVersion="24" />
</manifest>
XML
: > "$W/R.txt"
printf -- '-keep class com.kittenml.multimodal.** { *; }\n-keepclasseswithmembernames class * { native <methods>; }\n' > "$W/proguard.txt"
AAR=$OUT/multimodal-android-$VER.aar
(cd "$W" && zip -q -r -X output.aar AndroidManifest.xml classes.jar jni assets R.txt proguard.txt)
ALIGN=$("$TC/llvm-readelf" -lW "$W/jni/arm64-v8a/libmultimodal.so" | awk '/LOAD/{print $NF}' | sort -u | tr '\n' ' ')
ALIGN_JNI=$("$TC/llvm-readelf" -lW "$W/jni/arm64-v8a/libmultimodal_jni.so" | awk '/LOAD/{print $NF}' | sort -u | tr '\n' ' ')
NEEDED=$("$TC/llvm-readelf" -dW "$W/jni/arm64-v8a/libmultimodal_jni.so" | awk '/NEEDED/{print $NF}' | tr '\n' ' ')
for library in "$W/jni/arm64-v8a/"*.so; do
  load_alignments=$("$TC/llvm-readelf" -lW "$library" | awk '/LOAD/{print $NF}')
  [[ -n "$load_alignments" ]] || { echo "ELF LOAD segments missing from ${library##*/}" >&2; exit 1; }
  while IFS= read -r load_alignment; do
    (( load_alignment >= 16384 )) || { echo "ELF LOAD alignment below 16 KiB in ${library##*/}: $load_alignment" >&2; exit 1; }
  done <<< "$load_alignments"
done
mv -- "$W/output.aar" "$AAR"
echo "{\"aar\":\"$AAR\",\"bytes\":$(stat -c %s "$AAR"),\"sha256\":\"$(sha256sum "$AAR" | cut -d' ' -f1)\",\"load_align_core\":\"$ALIGN\",\"load_align_jni\":\"$ALIGN_JNI\",\"jni_needed\":\"$NEEDED\"}"
