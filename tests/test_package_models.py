"""Every catalog model and precision runs from every release package, or the gap is written down (issue #392)."""
import json
import re
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
from package_release import ios_runners

# The iPhone is not a package in packaging/runners.json: one app, built by packaging/ios/build_ios.sh.
IPHONE = "ios-arm64"
# The app does not request extended-virtual-addressing: an iPhone 17 Pro could not map a 7.34 GB file (the largest it
# loaded is 5.08 GB).
IPHONE_MAP_LIMIT = 7_300_000_000
# Precisions these rules would let the app run that an iPhone 17 Pro could not, or never loaded: see GAPS.
IPHONE_FAILED = {("cohere-transcribe-2.0", "bf16"), ("wan2.2-ti2v-5b", "q4_k"), ("wan2.2-ti2v-5b", "q8_0")}
# The names a catalog uses in cpu_platforms and backend_platforms, by the start of the package's name.
SYSTEMS = {"linux-x64": "linux-x86_64", "linux-arm64": "linux-arm64", "macos-arm64": "darwin-arm64",
           "windows-x64": "windows", "android-arm64": "android-arm64"}


# Known gaps (issue #392): (package, model, precision), one per line. Delete your own lines when they run there; the
# test fails until you do. Keep the blank lines: they let pull requests delete neighbouring entries without a conflict.
GAPS = {
    ("linux-x64-cpu", "ast-audioset", "q8_0"),


    ("linux-x64-cpu", "flux-2-klein-4b", "f32"),
    ("linux-x64-cpu", "flux-2-klein-4b", "f16"),
    ("linux-x64-cpu", "flux-2-klein-4b", "fp8"),
    ("linux-x64-cpu", "flux-2-klein-4b", "nvfp4"),
    ("linux-x64-cpu", "flux-2-klein-4b", "q6_k"),
    ("linux-x64-cpu", "flux-2-klein-4b", "q5_k"),
    ("linux-x64-cpu", "flux-2-klein-4b", "q5_1"),
    ("linux-x64-cpu", "flux-2-klein-4b", "q5_0"),
    ("linux-x64-cpu", "flux-2-klein-4b", "q4_k"),
    ("linux-x64-cpu", "flux-2-klein-4b", "q4_1"),
    ("linux-x64-cpu", "flux-2-klein-4b", "q4_0"),
    ("linux-x64-cpu", "flux-2-klein-4b", "q3_k"),
    ("linux-x64-cpu", "flux-2-klein-4b", "q2_k"),

    ("linux-x64-cpu", "kitten-tts-2-gguf", "ternary"),

    ("linux-x64-cpu", "ltx-2.5-distilled", "bf16"),
    ("linux-x64-cpu", "ltx-2.5-distilled", "q8_0"),

    ("linux-x64-cpu", "nemotron-3.5-asr-streaming", "bf16"),

    ("linux-x64-cpu", "vieneu-v3-turbo", "bf16"),

    ("linux-x64-rocm", "ast-audioset", "q8_0"),

    ("linux-x64-rocm", "flux-2-klein-4b", "f32"),
    ("linux-x64-rocm", "flux-2-klein-4b", "fp8"),
    ("linux-x64-rocm", "flux-2-klein-4b", "nvfp4"),
    ("linux-x64-rocm", "flux-2-klein-4b", "q6_k"),
    ("linux-x64-rocm", "flux-2-klein-4b", "q5_k"),
    ("linux-x64-rocm", "flux-2-klein-4b", "q5_1"),
    ("linux-x64-rocm", "flux-2-klein-4b", "q5_0"),
    ("linux-x64-rocm", "flux-2-klein-4b", "q4_1"),
    ("linux-x64-rocm", "flux-2-klein-4b", "q4_0"),
    ("linux-x64-rocm", "flux-2-klein-4b", "q3_k"),
    ("linux-x64-rocm", "flux-2-klein-4b", "q2_k"),

    ("linux-x64-rocm", "ltx-2.5-distilled", "bf16"),
    ("linux-x64-rocm", "ltx-2.5-distilled", "q8_0"),

    ("linux-arm64-cpu", "ast-audioset", "f32"),
    ("linux-arm64-cpu", "ast-audioset", "f16"),
    ("linux-arm64-cpu", "ast-audioset", "bf16"),
    ("linux-arm64-cpu", "ast-audioset", "q8_0"),

    ("linux-arm64-cpu", "chatterbox-turbo-clone", "f32"),
    ("linux-arm64-cpu", "chatterbox-turbo-clone", "bf16"),
    ("linux-arm64-cpu", "chatterbox-turbo-clone", "f16"),
    ("linux-arm64-cpu", "chatterbox-turbo-clone", "q8_0"),
    ("linux-arm64-cpu", "chatterbox-turbo-clone", "q4_k"),

    ("linux-arm64-cpu", "flux-2-klein-4b", "f32"),
    ("linux-arm64-cpu", "flux-2-klein-4b", "bf16"),
    ("linux-arm64-cpu", "flux-2-klein-4b", "f16"),
    ("linux-arm64-cpu", "flux-2-klein-4b", "fp8"),
    ("linux-arm64-cpu", "flux-2-klein-4b", "nvfp4"),
    ("linux-arm64-cpu", "flux-2-klein-4b", "q8_0"),
    ("linux-arm64-cpu", "flux-2-klein-4b", "q6_k"),
    ("linux-arm64-cpu", "flux-2-klein-4b", "q5_k"),
    ("linux-arm64-cpu", "flux-2-klein-4b", "q5_1"),
    ("linux-arm64-cpu", "flux-2-klein-4b", "q5_0"),
    ("linux-arm64-cpu", "flux-2-klein-4b", "q4_k"),
    ("linux-arm64-cpu", "flux-2-klein-4b", "q4_1"),
    ("linux-arm64-cpu", "flux-2-klein-4b", "q4_0"),
    ("linux-arm64-cpu", "flux-2-klein-4b", "q3_k"),
    ("linux-arm64-cpu", "flux-2-klein-4b", "q2_k"),

    ("linux-arm64-cpu", "indic-conformer-nemo-hi", "f32"),

    ("linux-arm64-cpu", "kitten-tts-2-gguf", "ternary"),

    ("linux-arm64-cpu", "kyutai", "bf16"),

    ("linux-arm64-cpu", "ltx-2.5-distilled", "bf16"),
    ("linux-arm64-cpu", "ltx-2.5-distilled", "q8_0"),

    ("linux-arm64-cpu", "moonshine-streaming-medium", "f32"),
    ("linux-arm64-cpu", "moonshine-streaming-medium", "bf16"),
    ("linux-arm64-cpu", "moonshine-streaming-medium", "f16"),
    ("linux-arm64-cpu", "moonshine-streaming-medium", "q8_0"),

    ("linux-arm64-cpu", "moonshine-streaming-small", "f32"),
    ("linux-arm64-cpu", "moonshine-streaming-small", "bf16"),
    ("linux-arm64-cpu", "moonshine-streaming-small", "f16"),
    ("linux-arm64-cpu", "moonshine-streaming-small", "q8_0"),

    ("linux-arm64-cpu", "moonshine-streaming-tiny", "f32"),
    ("linux-arm64-cpu", "moonshine-streaming-tiny", "bf16"),
    ("linux-arm64-cpu", "moonshine-streaming-tiny", "f16"),
    ("linux-arm64-cpu", "moonshine-streaming-tiny", "q8_0"),

    ("linux-arm64-cpu", "nemotron-3-diarization", "f32"),
    ("linux-arm64-cpu", "nemotron-3-diarization", "bf16"),
    ("linux-arm64-cpu", "nemotron-3-diarization", "f16"),
    ("linux-arm64-cpu", "nemotron-3-diarization", "q8_0"),

    ("linux-arm64-cpu", "nemotron-3.5-asr-streaming", "f32"),
    ("linux-arm64-cpu", "nemotron-3.5-asr-streaming", "f16"),
    ("linux-arm64-cpu", "nemotron-3.5-asr-streaming", "bf16"),
    ("linux-arm64-cpu", "nemotron-3.5-asr-streaming", "q8_0"),

    ("linux-arm64-cpu", "parakeet", "f32"),
    ("linux-arm64-cpu", "parakeet", "bf16"),
    ("linux-arm64-cpu", "parakeet", "f16"),
    ("linux-arm64-cpu", "parakeet", "q8_0"),
    ("linux-arm64-cpu", "parakeet", "q4_k"),

    ("linux-arm64-cpu", "qwen-image-2.1-turbo", "f32"),
    ("linux-arm64-cpu", "qwen-image-2.1-turbo", "bf16"),
    ("linux-arm64-cpu", "qwen-image-2.1-turbo", "f16"),
    ("linux-arm64-cpu", "qwen-image-2.1-turbo", "q8_0"),
    ("linux-arm64-cpu", "qwen-image-2.1-turbo", "q4_k"),

    ("linux-arm64-cpu", "qwen3-asr", "f32"),
    ("linux-arm64-cpu", "qwen3-asr", "bf16"),
    ("linux-arm64-cpu", "qwen3-asr", "f16"),
    ("linux-arm64-cpu", "qwen3-asr", "q8_0"),
    ("linux-arm64-cpu", "qwen3-asr", "q4_k"),

    ("linux-arm64-cpu", "vieneu-v3-turbo", "int8"),
    ("linux-arm64-cpu", "vieneu-v3-turbo", "bf16"),

    ("linux-arm64-cpu", "wespeaker-resnet34-lm", "f32"),
    ("linux-arm64-cpu", "wespeaker-resnet34-lm", "f16"),
    ("linux-arm64-cpu", "wespeaker-resnet34-lm", "bf16"),

    ("linux-arm64-cpu", "z-image-turbo", "bf16"),
    ("linux-arm64-cpu", "z-image-turbo", "f32"),
    ("linux-arm64-cpu", "z-image-turbo", "f16"),
    ("linux-arm64-cpu", "z-image-turbo", "q8_0"),
    ("linux-arm64-cpu", "z-image-turbo", "q4_k"),

    ("macos-arm64-metal", "chatterbox-turbo-clone", "f32"),
    ("macos-arm64-metal", "chatterbox-turbo-clone", "bf16"),
    ("macos-arm64-metal", "chatterbox-turbo-clone", "f16"),
    ("macos-arm64-metal", "chatterbox-turbo-clone", "q8_0"),
    ("macos-arm64-metal", "chatterbox-turbo-clone", "q4_k"),

    ("macos-arm64-metal", "flux-2-klein-4b", "f32"),
    ("macos-arm64-metal", "flux-2-klein-4b", "bf16"),
    ("macos-arm64-metal", "flux-2-klein-4b", "f16"),
    ("macos-arm64-metal", "flux-2-klein-4b", "fp8"),
    ("macos-arm64-metal", "flux-2-klein-4b", "nvfp4"),
    ("macos-arm64-metal", "flux-2-klein-4b", "q8_0"),
    ("macos-arm64-metal", "flux-2-klein-4b", "q6_k"),
    ("macos-arm64-metal", "flux-2-klein-4b", "q5_k"),
    ("macos-arm64-metal", "flux-2-klein-4b", "q5_1"),
    ("macos-arm64-metal", "flux-2-klein-4b", "q5_0"),
    ("macos-arm64-metal", "flux-2-klein-4b", "q4_k"),
    ("macos-arm64-metal", "flux-2-klein-4b", "q4_1"),
    ("macos-arm64-metal", "flux-2-klein-4b", "q4_0"),
    ("macos-arm64-metal", "flux-2-klein-4b", "q3_k"),
    ("macos-arm64-metal", "flux-2-klein-4b", "q2_k"),

    ("macos-arm64-metal", "indic-conformer-nemo-hi", "f32"),

    ("macos-arm64-metal", "kitten-tts-2-gguf", "ternary"),

    ("macos-arm64-metal", "kyutai", "bf16"),

    ("macos-arm64-metal", "ltx-2.5-distilled", "bf16"),
    ("macos-arm64-metal", "ltx-2.5-distilled", "q8_0"),

    ("macos-arm64-metal", "moonshine-streaming-medium", "f32"),
    ("macos-arm64-metal", "moonshine-streaming-medium", "bf16"),
    ("macos-arm64-metal", "moonshine-streaming-medium", "f16"),
    ("macos-arm64-metal", "moonshine-streaming-medium", "q8_0"),

    ("macos-arm64-metal", "moonshine-streaming-small", "f32"),
    ("macos-arm64-metal", "moonshine-streaming-small", "bf16"),
    ("macos-arm64-metal", "moonshine-streaming-small", "f16"),
    ("macos-arm64-metal", "moonshine-streaming-small", "q8_0"),

    ("macos-arm64-metal", "moonshine-streaming-tiny", "f32"),
    ("macos-arm64-metal", "moonshine-streaming-tiny", "bf16"),
    ("macos-arm64-metal", "moonshine-streaming-tiny", "f16"),
    ("macos-arm64-metal", "moonshine-streaming-tiny", "q8_0"),

    ("macos-arm64-metal", "nemotron-3-diarization", "f32"),
    ("macos-arm64-metal", "nemotron-3-diarization", "bf16"),
    ("macos-arm64-metal", "nemotron-3-diarization", "f16"),
    ("macos-arm64-metal", "nemotron-3-diarization", "q8_0"),

    ("macos-arm64-metal", "qwen-image-2.1-turbo", "f32"),
    ("macos-arm64-metal", "qwen-image-2.1-turbo", "bf16"),
    ("macos-arm64-metal", "qwen-image-2.1-turbo", "f16"),
    ("macos-arm64-metal", "qwen-image-2.1-turbo", "q8_0"),
    ("macos-arm64-metal", "qwen-image-2.1-turbo", "q4_k"),

    ("macos-arm64-metal", "vieneu-v3-turbo", "int8"),
    ("macos-arm64-metal", "vieneu-v3-turbo", "bf16"),

    ("macos-arm64-metal", "wespeaker-resnet34-lm", "f32"),
    ("macos-arm64-metal", "wespeaker-resnet34-lm", "f16"),
    ("macos-arm64-metal", "wespeaker-resnet34-lm", "bf16"),

    ("macos-arm64-metal", "z-image-turbo", "bf16"),
    ("macos-arm64-metal", "z-image-turbo", "f32"),
    ("macos-arm64-metal", "z-image-turbo", "f16"),
    ("macos-arm64-metal", "z-image-turbo", "q8_0"),
    ("macos-arm64-metal", "z-image-turbo", "q4_k"),

    ("macos-arm64-cpu", "ast-audioset", "f32"),
    ("macos-arm64-cpu", "ast-audioset", "f16"),
    ("macos-arm64-cpu", "ast-audioset", "bf16"),
    ("macos-arm64-cpu", "ast-audioset", "q8_0"),

    ("macos-arm64-cpu", "chatterbox-turbo", "f32"),
    ("macos-arm64-cpu", "chatterbox-turbo", "bf16"),
    ("macos-arm64-cpu", "chatterbox-turbo", "f16"),
    ("macos-arm64-cpu", "chatterbox-turbo", "q4_k"),

    ("macos-arm64-cpu", "chatterbox-turbo-clone", "f32"),
    ("macos-arm64-cpu", "chatterbox-turbo-clone", "bf16"),
    ("macos-arm64-cpu", "chatterbox-turbo-clone", "f16"),
    ("macos-arm64-cpu", "chatterbox-turbo-clone", "q8_0"),
    ("macos-arm64-cpu", "chatterbox-turbo-clone", "q4_k"),

    ("macos-arm64-cpu", "cohere-transcribe-2.0", "bf16"),
    ("macos-arm64-cpu", "cohere-transcribe-2.0", "q8_0"),
    ("macos-arm64-cpu", "cohere-transcribe-2.0", "q4_k"),

    ("macos-arm64-cpu", "cohere-transcribe-2.0-nano", "bf16"),
    ("macos-arm64-cpu", "cohere-transcribe-2.0-nano", "q8_0"),
    ("macos-arm64-cpu", "cohere-transcribe-2.0-nano", "q4_k"),

    ("macos-arm64-cpu", "flux-2-klein-4b", "f32"),
    ("macos-arm64-cpu", "flux-2-klein-4b", "bf16"),
    ("macos-arm64-cpu", "flux-2-klein-4b", "f16"),
    ("macos-arm64-cpu", "flux-2-klein-4b", "fp8"),
    ("macos-arm64-cpu", "flux-2-klein-4b", "nvfp4"),
    ("macos-arm64-cpu", "flux-2-klein-4b", "q8_0"),
    ("macos-arm64-cpu", "flux-2-klein-4b", "q6_k"),
    ("macos-arm64-cpu", "flux-2-klein-4b", "q5_k"),
    ("macos-arm64-cpu", "flux-2-klein-4b", "q5_1"),
    ("macos-arm64-cpu", "flux-2-klein-4b", "q5_0"),
    ("macos-arm64-cpu", "flux-2-klein-4b", "q4_k"),
    ("macos-arm64-cpu", "flux-2-klein-4b", "q4_1"),
    ("macos-arm64-cpu", "flux-2-klein-4b", "q4_0"),
    ("macos-arm64-cpu", "flux-2-klein-4b", "q3_k"),
    ("macos-arm64-cpu", "flux-2-klein-4b", "q2_k"),

    ("macos-arm64-cpu", "indic-conformer-nemo-hi", "f32"),

    ("macos-arm64-cpu", "kitten-tts-2-gguf", "ternary"),

    ("macos-arm64-cpu", "kyutai", "bf16"),

    ("macos-arm64-cpu", "ltx-2.5-distilled", "bf16"),
    ("macos-arm64-cpu", "ltx-2.5-distilled", "q8_0"),

    ("macos-arm64-cpu", "moonshine-streaming-medium", "f32"),
    ("macos-arm64-cpu", "moonshine-streaming-medium", "bf16"),
    ("macos-arm64-cpu", "moonshine-streaming-medium", "f16"),
    ("macos-arm64-cpu", "moonshine-streaming-medium", "q8_0"),

    ("macos-arm64-cpu", "moonshine-streaming-small", "f32"),
    ("macos-arm64-cpu", "moonshine-streaming-small", "bf16"),
    ("macos-arm64-cpu", "moonshine-streaming-small", "f16"),
    ("macos-arm64-cpu", "moonshine-streaming-small", "q8_0"),

    ("macos-arm64-cpu", "moonshine-streaming-tiny", "f32"),
    ("macos-arm64-cpu", "moonshine-streaming-tiny", "bf16"),
    ("macos-arm64-cpu", "moonshine-streaming-tiny", "f16"),
    ("macos-arm64-cpu", "moonshine-streaming-tiny", "q8_0"),

    ("macos-arm64-cpu", "nemotron-3-diarization", "f32"),
    ("macos-arm64-cpu", "nemotron-3-diarization", "bf16"),
    ("macos-arm64-cpu", "nemotron-3-diarization", "f16"),
    ("macos-arm64-cpu", "nemotron-3-diarization", "q8_0"),

    ("macos-arm64-cpu", "nemotron-3.5-asr-streaming", "f32"),
    ("macos-arm64-cpu", "nemotron-3.5-asr-streaming", "f16"),
    ("macos-arm64-cpu", "nemotron-3.5-asr-streaming", "bf16"),
    ("macos-arm64-cpu", "nemotron-3.5-asr-streaming", "q8_0"),

    ("macos-arm64-cpu", "qwen-image-2.1-turbo", "f32"),
    ("macos-arm64-cpu", "qwen-image-2.1-turbo", "bf16"),
    ("macos-arm64-cpu", "qwen-image-2.1-turbo", "f16"),
    ("macos-arm64-cpu", "qwen-image-2.1-turbo", "q8_0"),
    ("macos-arm64-cpu", "qwen-image-2.1-turbo", "q4_k"),

    ("macos-arm64-cpu", "vieneu-v3-turbo", "int8"),
    ("macos-arm64-cpu", "vieneu-v3-turbo", "bf16"),

    ("macos-arm64-cpu", "wespeaker-resnet34-lm", "f32"),
    ("macos-arm64-cpu", "wespeaker-resnet34-lm", "f16"),
    ("macos-arm64-cpu", "wespeaker-resnet34-lm", "bf16"),

    ("macos-arm64-cpu", "z-image-turbo", "bf16"),
    ("macos-arm64-cpu", "z-image-turbo", "f32"),
    ("macos-arm64-cpu", "z-image-turbo", "f16"),
    ("macos-arm64-cpu", "z-image-turbo", "q8_0"),
    ("macos-arm64-cpu", "z-image-turbo", "q4_k"),

    ("windows-x64-cpu", "ast-audioset", "f32"),
    ("windows-x64-cpu", "ast-audioset", "f16"),
    ("windows-x64-cpu", "ast-audioset", "bf16"),
    ("windows-x64-cpu", "ast-audioset", "q8_0"),

    ("windows-x64-cpu", "chatterbox-turbo-clone", "f32"),
    ("windows-x64-cpu", "chatterbox-turbo-clone", "bf16"),
    ("windows-x64-cpu", "chatterbox-turbo-clone", "f16"),
    ("windows-x64-cpu", "chatterbox-turbo-clone", "q8_0"),
    ("windows-x64-cpu", "chatterbox-turbo-clone", "q4_k"),

    ("windows-x64-cpu", "flux-2-klein-4b", "f32"),
    ("windows-x64-cpu", "flux-2-klein-4b", "bf16"),
    ("windows-x64-cpu", "flux-2-klein-4b", "f16"),
    ("windows-x64-cpu", "flux-2-klein-4b", "fp8"),
    ("windows-x64-cpu", "flux-2-klein-4b", "nvfp4"),
    ("windows-x64-cpu", "flux-2-klein-4b", "q8_0"),
    ("windows-x64-cpu", "flux-2-klein-4b", "q6_k"),
    ("windows-x64-cpu", "flux-2-klein-4b", "q5_k"),
    ("windows-x64-cpu", "flux-2-klein-4b", "q5_1"),
    ("windows-x64-cpu", "flux-2-klein-4b", "q5_0"),
    ("windows-x64-cpu", "flux-2-klein-4b", "q4_k"),
    ("windows-x64-cpu", "flux-2-klein-4b", "q4_1"),
    ("windows-x64-cpu", "flux-2-klein-4b", "q4_0"),
    ("windows-x64-cpu", "flux-2-klein-4b", "q3_k"),
    ("windows-x64-cpu", "flux-2-klein-4b", "q2_k"),

    ("windows-x64-cpu", "indic-conformer-nemo-hi", "f32"),

    ("windows-x64-cpu", "kitten-tts-2-gguf", "ternary"),

    ("windows-x64-cpu", "ltx-2.5-dev", "f32"),
    ("windows-x64-cpu", "ltx-2.5-dev", "bf16"),
    ("windows-x64-cpu", "ltx-2.5-dev", "f16"),
    ("windows-x64-cpu", "ltx-2.5-dev", "q8_0"),
    ("windows-x64-cpu", "ltx-2.5-dev", "q4_k"),

    ("windows-x64-cpu", "ltx-2.5-distilled", "bf16"),
    ("windows-x64-cpu", "ltx-2.5-distilled", "q8_0"),

    ("windows-x64-cpu", "moonshine-streaming-medium", "f32"),
    ("windows-x64-cpu", "moonshine-streaming-medium", "bf16"),
    ("windows-x64-cpu", "moonshine-streaming-medium", "f16"),
    ("windows-x64-cpu", "moonshine-streaming-medium", "q8_0"),

    ("windows-x64-cpu", "moonshine-streaming-small", "f32"),
    ("windows-x64-cpu", "moonshine-streaming-small", "bf16"),
    ("windows-x64-cpu", "moonshine-streaming-small", "f16"),
    ("windows-x64-cpu", "moonshine-streaming-small", "q8_0"),

    ("windows-x64-cpu", "moonshine-streaming-tiny", "f32"),
    ("windows-x64-cpu", "moonshine-streaming-tiny", "bf16"),
    ("windows-x64-cpu", "moonshine-streaming-tiny", "f16"),
    ("windows-x64-cpu", "moonshine-streaming-tiny", "q8_0"),

    ("windows-x64-cpu", "nemotron-3-diarization", "f32"),
    ("windows-x64-cpu", "nemotron-3-diarization", "bf16"),
    ("windows-x64-cpu", "nemotron-3-diarization", "f16"),
    ("windows-x64-cpu", "nemotron-3-diarization", "q8_0"),

    ("windows-x64-cpu", "nemotron-3.5-asr-streaming", "f32"),
    ("windows-x64-cpu", "nemotron-3.5-asr-streaming", "f16"),
    ("windows-x64-cpu", "nemotron-3.5-asr-streaming", "bf16"),
    ("windows-x64-cpu", "nemotron-3.5-asr-streaming", "q8_0"),

    ("windows-x64-cpu", "qwen-image-2.1-turbo", "f32"),
    ("windows-x64-cpu", "qwen-image-2.1-turbo", "bf16"),
    ("windows-x64-cpu", "qwen-image-2.1-turbo", "f16"),
    ("windows-x64-cpu", "qwen-image-2.1-turbo", "q8_0"),
    ("windows-x64-cpu", "qwen-image-2.1-turbo", "q4_k"),

    ("windows-x64-cpu", "qwen3-tts-base", "f32"),
    ("windows-x64-cpu", "qwen3-tts-base", "bf16"),
    ("windows-x64-cpu", "qwen3-tts-base", "f16"),
    ("windows-x64-cpu", "qwen3-tts-base", "q8_0"),
    ("windows-x64-cpu", "qwen3-tts-base", "q4_k"),

    ("windows-x64-cpu", "qwen3-tts-custom", "f32"),
    ("windows-x64-cpu", "qwen3-tts-custom", "bf16"),
    ("windows-x64-cpu", "qwen3-tts-custom", "f16"),
    ("windows-x64-cpu", "qwen3-tts-custom", "q8_0"),
    ("windows-x64-cpu", "qwen3-tts-custom", "q4_k"),

    ("windows-x64-cpu", "vieneu-v3-turbo", "bf16"),

    ("windows-x64-cpu", "wan2.2-ti2v-5b", "mixed"),
    ("windows-x64-cpu", "wan2.2-ti2v-5b", "bf16"),
    ("windows-x64-cpu", "wan2.2-ti2v-5b", "f16"),
    ("windows-x64-cpu", "wan2.2-ti2v-5b", "f32"),
    ("windows-x64-cpu", "wan2.2-ti2v-5b", "q8_0"),
    ("windows-x64-cpu", "wan2.2-ti2v-5b", "q4_k"),

    ("windows-x64-cpu", "wespeaker-resnet34-lm", "f32"),
    ("windows-x64-cpu", "wespeaker-resnet34-lm", "f16"),
    ("windows-x64-cpu", "wespeaker-resnet34-lm", "bf16"),

    ("windows-x64-cpu", "z-image-turbo", "bf16"),
    ("windows-x64-cpu", "z-image-turbo", "f32"),
    ("windows-x64-cpu", "z-image-turbo", "f16"),
    ("windows-x64-cpu", "z-image-turbo", "q8_0"),
    ("windows-x64-cpu", "z-image-turbo", "q4_k"),

    ("windows-x64-cuda", "ast-audioset", "f32"),
    ("windows-x64-cuda", "ast-audioset", "f16"),
    ("windows-x64-cuda", "ast-audioset", "bf16"),
    ("windows-x64-cuda", "ast-audioset", "q8_0"),

    ("windows-x64-cuda", "chatterbox-turbo-clone", "f32"),
    ("windows-x64-cuda", "chatterbox-turbo-clone", "bf16"),
    ("windows-x64-cuda", "chatterbox-turbo-clone", "f16"),
    ("windows-x64-cuda", "chatterbox-turbo-clone", "q8_0"),
    ("windows-x64-cuda", "chatterbox-turbo-clone", "q4_k"),

    ("windows-x64-cuda", "flux-2-klein-4b", "f32"),
    ("windows-x64-cuda", "flux-2-klein-4b", "bf16"),
    ("windows-x64-cuda", "flux-2-klein-4b", "f16"),
    ("windows-x64-cuda", "flux-2-klein-4b", "fp8"),
    ("windows-x64-cuda", "flux-2-klein-4b", "nvfp4"),
    ("windows-x64-cuda", "flux-2-klein-4b", "q8_0"),
    ("windows-x64-cuda", "flux-2-klein-4b", "q6_k"),
    ("windows-x64-cuda", "flux-2-klein-4b", "q5_k"),
    ("windows-x64-cuda", "flux-2-klein-4b", "q5_1"),
    ("windows-x64-cuda", "flux-2-klein-4b", "q5_0"),
    ("windows-x64-cuda", "flux-2-klein-4b", "q4_k"),
    ("windows-x64-cuda", "flux-2-klein-4b", "q4_1"),
    ("windows-x64-cuda", "flux-2-klein-4b", "q4_0"),
    ("windows-x64-cuda", "flux-2-klein-4b", "q3_k"),
    ("windows-x64-cuda", "flux-2-klein-4b", "q2_k"),

    ("windows-x64-cuda", "indic-conformer-nemo-hi", "f32"),

    ("windows-x64-cuda", "ltx-2.5-dev", "f32"),
    ("windows-x64-cuda", "ltx-2.5-dev", "bf16"),
    ("windows-x64-cuda", "ltx-2.5-dev", "f16"),
    ("windows-x64-cuda", "ltx-2.5-dev", "q8_0"),
    ("windows-x64-cuda", "ltx-2.5-dev", "q4_k"),

    ("windows-x64-cuda", "ltx-2.5-distilled", "bf16"),
    ("windows-x64-cuda", "ltx-2.5-distilled", "q8_0"),

    ("windows-x64-cuda", "moonshine-streaming-medium", "f32"),
    ("windows-x64-cuda", "moonshine-streaming-medium", "bf16"),
    ("windows-x64-cuda", "moonshine-streaming-medium", "f16"),
    ("windows-x64-cuda", "moonshine-streaming-medium", "q8_0"),

    ("windows-x64-cuda", "moonshine-streaming-small", "f32"),
    ("windows-x64-cuda", "moonshine-streaming-small", "bf16"),
    ("windows-x64-cuda", "moonshine-streaming-small", "f16"),
    ("windows-x64-cuda", "moonshine-streaming-small", "q8_0"),

    ("windows-x64-cuda", "moonshine-streaming-tiny", "f32"),
    ("windows-x64-cuda", "moonshine-streaming-tiny", "bf16"),
    ("windows-x64-cuda", "moonshine-streaming-tiny", "f16"),
    ("windows-x64-cuda", "moonshine-streaming-tiny", "q8_0"),

    ("windows-x64-cuda", "nemotron-3-diarization", "f32"),
    ("windows-x64-cuda", "nemotron-3-diarization", "bf16"),
    ("windows-x64-cuda", "nemotron-3-diarization", "f16"),
    ("windows-x64-cuda", "nemotron-3-diarization", "q8_0"),

    ("windows-x64-cuda", "nemotron-3.5-asr-streaming", "f32"),
    ("windows-x64-cuda", "nemotron-3.5-asr-streaming", "f16"),
    ("windows-x64-cuda", "nemotron-3.5-asr-streaming", "bf16"),
    ("windows-x64-cuda", "nemotron-3.5-asr-streaming", "q8_0"),

    ("windows-x64-cuda", "qwen-image-2.1-turbo", "f32"),
    ("windows-x64-cuda", "qwen-image-2.1-turbo", "bf16"),
    ("windows-x64-cuda", "qwen-image-2.1-turbo", "f16"),
    ("windows-x64-cuda", "qwen-image-2.1-turbo", "q8_0"),
    ("windows-x64-cuda", "qwen-image-2.1-turbo", "q4_k"),

    ("windows-x64-cuda", "qwen3-tts-base", "f32"),
    ("windows-x64-cuda", "qwen3-tts-base", "bf16"),
    ("windows-x64-cuda", "qwen3-tts-base", "f16"),
    ("windows-x64-cuda", "qwen3-tts-base", "q8_0"),
    ("windows-x64-cuda", "qwen3-tts-base", "q4_k"),

    ("windows-x64-cuda", "qwen3-tts-custom", "f32"),
    ("windows-x64-cuda", "qwen3-tts-custom", "bf16"),
    ("windows-x64-cuda", "qwen3-tts-custom", "f16"),
    ("windows-x64-cuda", "qwen3-tts-custom", "q8_0"),
    ("windows-x64-cuda", "qwen3-tts-custom", "q4_k"),

    ("windows-x64-cuda", "vieneu-v3-turbo", "bf16"),

    ("windows-x64-cuda", "wan2.2-ti2v-5b", "mixed"),
    ("windows-x64-cuda", "wan2.2-ti2v-5b", "bf16"),
    ("windows-x64-cuda", "wan2.2-ti2v-5b", "f16"),
    ("windows-x64-cuda", "wan2.2-ti2v-5b", "f32"),
    ("windows-x64-cuda", "wan2.2-ti2v-5b", "q8_0"),
    ("windows-x64-cuda", "wan2.2-ti2v-5b", "q4_k"),

    ("windows-x64-cuda", "wespeaker-resnet34-lm", "f32"),
    ("windows-x64-cuda", "wespeaker-resnet34-lm", "f16"),
    ("windows-x64-cuda", "wespeaker-resnet34-lm", "bf16"),

    ("windows-x64-cuda", "z-image-turbo", "bf16"),
    ("windows-x64-cuda", "z-image-turbo", "f32"),
    ("windows-x64-cuda", "z-image-turbo", "f16"),
    ("windows-x64-cuda", "z-image-turbo", "q8_0"),
    ("windows-x64-cuda", "z-image-turbo", "q4_k"),

    ("android-arm64", "chatterbox-turbo-clone", "f32"),
    ("android-arm64", "chatterbox-turbo-clone", "bf16"),
    ("android-arm64", "chatterbox-turbo-clone", "f16"),
    ("android-arm64", "chatterbox-turbo-clone", "q8_0"),
    ("android-arm64", "chatterbox-turbo-clone", "q4_k"),

    ("android-arm64", "flux-2-klein-4b", "f32"),
    ("android-arm64", "flux-2-klein-4b", "bf16"),
    ("android-arm64", "flux-2-klein-4b", "f16"),
    ("android-arm64", "flux-2-klein-4b", "fp8"),
    ("android-arm64", "flux-2-klein-4b", "nvfp4"),
    ("android-arm64", "flux-2-klein-4b", "q8_0"),
    ("android-arm64", "flux-2-klein-4b", "q6_k"),
    ("android-arm64", "flux-2-klein-4b", "q5_k"),
    ("android-arm64", "flux-2-klein-4b", "q5_1"),
    ("android-arm64", "flux-2-klein-4b", "q5_0"),
    ("android-arm64", "flux-2-klein-4b", "q4_k"),
    ("android-arm64", "flux-2-klein-4b", "q4_1"),
    ("android-arm64", "flux-2-klein-4b", "q4_0"),
    ("android-arm64", "flux-2-klein-4b", "q3_k"),
    ("android-arm64", "flux-2-klein-4b", "q2_k"),

    ("android-arm64", "kitten-tts-2-gguf", "ternary"),

    ("android-arm64", "kyutai", "bf16"),

    ("android-arm64", "ltx-2.5-distilled", "bf16"),
    ("android-arm64", "ltx-2.5-distilled", "q8_0"),

    ("android-arm64", "mithi", "f32"),

    ("android-arm64", "moonshine-streaming-medium", "f32"),
    ("android-arm64", "moonshine-streaming-medium", "bf16"),
    ("android-arm64", "moonshine-streaming-medium", "f16"),
    ("android-arm64", "moonshine-streaming-medium", "q8_0"),

    ("android-arm64", "moonshine-streaming-small", "f32"),
    ("android-arm64", "moonshine-streaming-small", "bf16"),
    ("android-arm64", "moonshine-streaming-small", "f16"),
    ("android-arm64", "moonshine-streaming-small", "q8_0"),

    ("android-arm64", "moonshine-streaming-tiny", "f32"),
    ("android-arm64", "moonshine-streaming-tiny", "bf16"),
    ("android-arm64", "moonshine-streaming-tiny", "f16"),
    ("android-arm64", "moonshine-streaming-tiny", "q8_0"),

    ("android-arm64", "nemotron-3-diarization", "f32"),
    ("android-arm64", "nemotron-3-diarization", "bf16"),
    ("android-arm64", "nemotron-3-diarization", "f16"),
    ("android-arm64", "nemotron-3-diarization", "q8_0"),

    ("android-arm64", "qwen-image-2.1-turbo", "f32"),
    ("android-arm64", "qwen-image-2.1-turbo", "bf16"),
    ("android-arm64", "qwen-image-2.1-turbo", "f16"),
    ("android-arm64", "qwen-image-2.1-turbo", "q8_0"),
    ("android-arm64", "qwen-image-2.1-turbo", "q4_k"),

    ("android-arm64", "vieneu-v3-turbo", "int8"),
    ("android-arm64", "vieneu-v3-turbo", "bf16"),

    ("android-arm64", "wespeaker-resnet34-lm", "f32"),
    ("android-arm64", "wespeaker-resnet34-lm", "f16"),
    ("android-arm64", "wespeaker-resnet34-lm", "bf16"),

    ("android-arm64", "z-image-turbo", "bf16"),
    ("android-arm64", "z-image-turbo", "f32"),
    ("android-arm64", "z-image-turbo", "f16"),
    ("android-arm64", "z-image-turbo", "q8_0"),
    ("android-arm64", "z-image-turbo", "q4_k"),

    # ios-arm64 is the iPhone app. Measured on an iPhone 17 Pro (iOS 26.3.1) with a test app without Apple's
    # increased memory limit (3376 MiB per app). "CLI:" is what `multimodal pull --device iphone` answers;
    # NOT RUN means the precision was never loaded on a phone.

    ("ios-arm64", "moonshine-streaming-tiny", "f32"),  # CLI: runs on CPU only on linux-x86_64
    ("ios-arm64", "moonshine-streaming-tiny", "bf16"),  # CLI: runs on CPU only on linux-x86_64
    ("ios-arm64", "moonshine-streaming-tiny", "f16"),  # CLI: runs on CPU only on linux-x86_64
    ("ios-arm64", "moonshine-streaming-tiny", "q8_0"),  # CLI: runs on CPU only on linux-x86_64

    ("ios-arm64", "moonshine-streaming-small", "f32"),  # CLI: runs on CPU only on linux-x86_64
    ("ios-arm64", "moonshine-streaming-small", "bf16"),  # CLI: runs on CPU only on linux-x86_64
    ("ios-arm64", "moonshine-streaming-small", "f16"),  # CLI: runs on CPU only on linux-x86_64
    ("ios-arm64", "moonshine-streaming-small", "q8_0"),  # CLI: runs on CPU only on linux-x86_64

    ("ios-arm64", "moonshine-streaming-medium", "f32"),  # CLI: runs on CPU only on linux-x86_64
    ("ios-arm64", "moonshine-streaming-medium", "bf16"),  # CLI: runs on CPU only on linux-x86_64
    ("ios-arm64", "moonshine-streaming-medium", "f16"),  # CLI: runs on CPU only on linux-x86_64
    ("ios-arm64", "moonshine-streaming-medium", "q8_0"),  # CLI: runs on CPU only on linux-x86_64

    ("ios-arm64", "wespeaker-resnet34-lm", "f32"),  # CLI: runs on CPU only on linux-x86_64
    ("ios-arm64", "wespeaker-resnet34-lm", "f16"),  # CLI: runs on CPU only on linux-x86_64
    ("ios-arm64", "wespeaker-resnet34-lm", "bf16"),  # CLI: runs on CPU only on linux-x86_64

    ("ios-arm64", "nemotron-3-diarization", "f32"),  # CLI: runs on CPU only on linux-x86_64
    ("ios-arm64", "nemotron-3-diarization", "bf16"),  # CLI: runs on CPU only on linux-x86_64
    ("ios-arm64", "nemotron-3-diarization", "f16"),  # CLI: runs on CPU only on linux-x86_64
    ("ios-arm64", "nemotron-3-diarization", "q8_0"),  # CLI: runs on CPU only on linux-x86_64

    ("ios-arm64", "parakeet", "bf16"),  # CLI: does not run on the iPhone (CPU precision of a GPU model)

    ("ios-arm64", "qwen3-asr", "bf16"),  # CLI: does not run on the iPhone (CPU precision of a GPU model)

    ("ios-arm64", "kokoro", "bf16"),  # CLI: does not run on the iPhone (CPU precision of a GPU model)
    ("ios-arm64", "kokoro", "f16"),  # CLI: does not run on the iPhone (CPU precision of a GPU model)
    ("ios-arm64", "kokoro", "q4_k"),  # CLI: does not run on the iPhone (CPU precision of a GPU model)
    ("ios-arm64", "kokoro", "f32-multilingual"),  # CLI: does not run on the iPhone (CPU precision of a GPU model)

    ("ios-arm64", "chatterbox-turbo-clone", "f32"),  # NOT RUN: the app lacks the voice-cloning patch
    ("ios-arm64", "chatterbox-turbo-clone", "bf16"),  # NOT RUN: the app lacks the voice-cloning patch
    ("ios-arm64", "chatterbox-turbo-clone", "f16"),  # NOT RUN: the app lacks the voice-cloning patch
    ("ios-arm64", "chatterbox-turbo-clone", "q8_0"),  # NOT RUN: the app lacks the voice-cloning patch
    ("ios-arm64", "chatterbox-turbo-clone", "q4_k"),  # NOT RUN: the app lacks the voice-cloning patch

    ("ios-arm64", "vieneu-v3-turbo", "int8"),  # CLI: runs on CPU only on linux-x86_64, windows
    ("ios-arm64", "vieneu-v3-turbo", "bf16"),  # CLI: is not available on iPhone CPU

    ("ios-arm64", "kitten-tts-2-gguf", "ternary"),  # CLI: is not available on iPhone Metal (not in the app)

    ("ios-arm64", "kyutai", "bf16"),  # CLI: runs on CPU only on linux-x86_64, windows

    ("ios-arm64", "mithi", "f32"),  # CLI: runs on CPU only on linux-x86_64, linux-arm64, darwin-arm64, windows

    ("ios-arm64", "breeze", "f32"),  # NOT RUN: copying its 14.65 GB file failed (Mercury error 1000)
    ("ios-arm64", "breeze", "bf16"),  # not enough memory or address space to map or read the 7.34 GB file
    ("ios-arm64", "breeze", "f16"),  # not enough memory or address space to map or read the 9.43 GB file

    ("ios-arm64", "drama", "iq3_xxs"),  # not enough memory or address space to map or read the 10.46 GB file

    ("ios-arm64", "cohere-transcribe-2.0", "bf16"),  # cannot allocate Cohere weights

    ("ios-arm64", "flux-2-klein-4b", "f32"),  # CLI: is not available on iPhone CPU
    ("ios-arm64", "flux-2-klein-4b", "bf16"),  # CLI: runs on CPU only on linux-x86_64
    ("ios-arm64", "flux-2-klein-4b", "f16"),  # CLI: is not available on iPhone CPU
    ("ios-arm64", "flux-2-klein-4b", "fp8"),  # CLI: is not available on iPhone CPU
    ("ios-arm64", "flux-2-klein-4b", "nvfp4"),  # CLI: is not available on iPhone CPU
    ("ios-arm64", "flux-2-klein-4b", "q8_0"),  # CLI: runs on CPU only on linux-x86_64
    ("ios-arm64", "flux-2-klein-4b", "q6_k"),  # CLI: is not available on iPhone CPU
    ("ios-arm64", "flux-2-klein-4b", "q5_k"),  # CLI: is not available on iPhone CPU
    ("ios-arm64", "flux-2-klein-4b", "q5_1"),  # CLI: is not available on iPhone CPU
    ("ios-arm64", "flux-2-klein-4b", "q5_0"),  # CLI: is not available on iPhone CPU
    ("ios-arm64", "flux-2-klein-4b", "q4_k"),  # CLI: is not available on iPhone CPU
    ("ios-arm64", "flux-2-klein-4b", "q4_1"),  # CLI: is not available on iPhone CPU
    ("ios-arm64", "flux-2-klein-4b", "q4_0"),  # CLI: is not available on iPhone CPU
    ("ios-arm64", "flux-2-klein-4b", "q3_k"),  # CLI: is not available on iPhone CPU
    ("ios-arm64", "flux-2-klein-4b", "q2_k"),  # CLI: is not available on iPhone CPU

    ("ios-arm64", "flux-3-image-klein", "f32"),  # CLI: does not run on the iPhone (use q4_k or q8_0)
    ("ios-arm64", "flux-3-image-klein", "bf16"),  # CLI: does not run on the iPhone (use q4_k or q8_0)
    ("ios-arm64", "flux-3-image-klein", "f16"),  # CLI: does not run on the iPhone (use q4_k or q8_0)
    ("ios-arm64", "flux-3-image-klein", "q8_0"),  # NOT RUN: needs the 8.06 GB file q4_k could not map
    ("ios-arm64", "flux-3-image-klein", "q4_k"),  # could not map the 8.06 GB text encoder

    ("ios-arm64", "ltx-2.5-dev", "f32"),  # CLI: does not run on the iPhone (use q4_k)
    ("ios-arm64", "ltx-2.5-dev", "bf16"),  # CLI: does not run on the iPhone (use q4_k)
    ("ios-arm64", "ltx-2.5-dev", "f16"),  # CLI: does not run on the iPhone (use q4_k)
    ("ios-arm64", "ltx-2.5-dev", "q8_0"),  # CLI: does not run on the iPhone (use q4_k)
    ("ios-arm64", "ltx-2.5-dev", "q4_k"),  # NOT RUN: 26.3 GB, the test host had 19 GB free (has a 9.08 GB file)

    ("ios-arm64", "minimax-h3-image", "f32"),  # CLI: does not run on the iPhone (converted on a computer)
    ("ios-arm64", "minimax-h3-image", "bf16"),  # CLI: does not run on the iPhone (converted on a computer)
    ("ios-arm64", "minimax-h3-image", "f16"),  # CLI: does not run on the iPhone (converted on a computer)
    ("ios-arm64", "minimax-h3-image", "q8_0"),  # CLI: does not run on the iPhone (converted on a computer)
    ("ios-arm64", "minimax-h3-image", "q4_k"),  # CLI: does not run on the iPhone (converted on a computer)

    ("ios-arm64", "qwen-image-2.1", "f32"),  # CLI: does not run on the iPhone (use q4_k or q8_0)
    ("ios-arm64", "qwen-image-2.1", "bf16"),  # CLI: does not run on the iPhone (use q4_k or q8_0)
    ("ios-arm64", "qwen-image-2.1", "f16"),  # CLI: does not run on the iPhone (use q4_k or q8_0)
    ("ios-arm64", "qwen-image-2.1", "q8_0"),  # NOT RUN: over the test host's free disk (text encoder is 17.53 GB)
    ("ios-arm64", "qwen-image-2.1", "q4_k"),  # NOT RUN: over the test host's free disk (text encoder is 17.53 GB)

    ("ios-arm64", "qwen-image-2.1-turbo", "f32"),  # CLI: runs on CPU only on linux-x86_64
    ("ios-arm64", "qwen-image-2.1-turbo", "bf16"),  # CLI: runs on CPU only on linux-x86_64
    ("ios-arm64", "qwen-image-2.1-turbo", "f16"),  # CLI: runs on CPU only on linux-x86_64
    ("ios-arm64", "qwen-image-2.1-turbo", "q8_0"),  # CLI: runs on CPU only on linux-x86_64
    ("ios-arm64", "qwen-image-2.1-turbo", "q4_k"),  # CLI: runs on CPU only on linux-x86_64

    ("ios-arm64", "wan2.2-ti2v-5b", "mixed"),  # CLI: does not run on the iPhone
    ("ios-arm64", "wan2.2-ti2v-5b", "bf16"),  # NOT RUN: over the test host's free disk (umt5 file is 11.36 GB)
    ("ios-arm64", "wan2.2-ti2v-5b", "f16"),  # NOT RUN: over the test host's free disk (umt5 file is 11.37 GB)
    ("ios-arm64", "wan2.2-ti2v-5b", "f32"),  # NOT RUN: over the test host's free disk (umt5 file is 20.62 GB)
    ("ios-arm64", "wan2.2-ti2v-5b", "q8_0"),  # NOT RUN: not tried after q4_k could not allocate
    ("ios-arm64", "wan2.2-ti2v-5b", "q4_k"),  # Metal buffer of 2975 MiB failed to allocate, then the app crashed

    ("ios-arm64", "z-image-turbo", "bf16"),  # CLI: runs on CPU only on linux-x86_64
    ("ios-arm64", "z-image-turbo", "f32"),  # CLI: runs on CPU only on linux-x86_64
    ("ios-arm64", "z-image-turbo", "f16"),  # CLI: runs on CPU only on linux-x86_64
    ("ios-arm64", "z-image-turbo", "q8_0"),  # CLI: runs on CPU only on linux-x86_64
    ("ios-arm64", "z-image-turbo", "q4_k"),  # CLI: runs on CPU only on linux-x86_64
}


def gaps(packaging, catalog, platform):
    """(model, precision) pairs that nothing in the package can run."""
    system = next(name for start, name in SYSTEMS.items() if platform.startswith(start))
    # A GPU package also carries its CPU package's engines.
    parts = {"cpu" if part.startswith("android") else part.rsplit("-", 1)[1]: packaging["platforms"][part]
             for part in (platform, packaging["cpu_fallbacks"].get(platform)) if part}

    def runs(model, precision):
        def allowed(backend):
            limits = precision.get("backend_platforms", {})
            only = precision.get("cpu_platforms") if backend == "cpu" else limits.get(backend)
            return not only or system in only

        backends = {backend for backend in precision["backends"] if allowed(backend)}
        name = precision.get("runner", model["runner"])
        # A GPU build also runs on the processor, but the CLI takes the runner's CPU build when the package has one.
        return any(model["id"] in runners.get(name, {}).get("models", ())
                   and backends & ({backend} if backend != "cpu" and name in parts.get("cpu", {}) else {backend, "cpu"})
                   for backend, runners in parts.items())

    return {(model["id"], tag) for model in catalog
            for tag, precision in model["precisions"].items() if not runs(model, precision)}


def iphone_gaps(packaging, catalog, sizes, script):
    """The pairs the iPhone app cannot run, by its build script and the rules of `multimodal --device iphone`."""
    profiles = packaging["platforms"]
    # The app carries the engines of the Mac packages, with the models those list for each.
    models = {name: set() for name, _, _ in ios_runners(profiles)}
    for platform in ("macos-arm64-metal", "macos-arm64-cpu"):
        for name, recipe in profiles[platform].items():
            models.get(name, set()).update(recipe["models"])
    # The iOS indic engine serves the Hindi NeMo model too, which the Mac packages do not list yet.
    models["indic"].add("indic-conformer-nemo-hi")
    # build_ios.sh adds voice cloning to the turbo engine with a patch.
    patches = re.search(r"MM_IOS_GGML_TTS_PATCHES:-([^}]*)\}", script)
    if "turbo-clone" in patches.group(1).split():
        models["turbo"].add("chatterbox-turbo-clone")

    def backends(precision):
        limits = {"cpu": precision.get("cpu_platforms"), **precision.get("backend_platforms", {})}
        return {backend for backend in precision["backends"] if not limits.get(backend) or IPHONE in limits[backend]}

    def runs(model, precision):
        if model["id"] not in models.get(precision.get("runner", model["runner"]), ()):
            return False
        if precision.get("source", model.get("source")) == "convert":
            return False  # converted on a computer, and only release files reach the phone
        if any(sizes[name] >= IPHONE_MAP_LIMIT for name in precision["files"]):
            return False
        if "metal" in backends(precision):
            return True
        # A CPU precision of a model that also runs on the GPU can need a plugin the app lacks: the catalog names it.
        return "cpu" in backends(precision) and (IPHONE in precision.get("cpu_platforms", ()) or not any(
            "metal" in backends(other) for other in model["precisions"].values()))

    return {(model["id"], tag) for model in catalog
            if any({"cpu", "metal"} & set(precision["backends"]) for precision in model["precisions"].values())
            for tag, precision in model["precisions"].items() if not runs(model, precision)}


class PackageModelsTest(unittest.TestCase):
    def test_every_precision_has_an_engine(self):
        packaging = json.loads((ROOT / "packaging" / "runners.json").read_text(encoding="utf-8"))
        catalog = [json.loads(path.read_text(encoding="utf-8")) for path in (ROOT / "models" / "catalog").glob("*.json")]
        self.assertLessEqual({platform for platform, _, _ in GAPS}, {*packaging["platforms"], IPHONE})
        sizes = json.loads((ROOT / "tools" / "gguf-release.json").read_text(encoding="utf-8"))["sizes"]
        script = (ROOT / "packaging" / "ios" / "build_ios.sh").read_text(encoding="utf-8")
        for platform in (*packaging["platforms"], IPHONE):
            with self.subTest(platform=platform):
                listed = {(model, precision) for package, model, precision in GAPS if package == platform}
                found = (iphone_gaps(packaging, catalog, sizes, script) | IPHONE_FAILED if platform == IPHONE
                         else gaps(packaging, catalog, platform))
                self.assertEqual(found, listed)


if __name__ == "__main__":
    unittest.main()
