"""Every catalog model and precision runs from every release package, or the gap is written down (issue #392)."""
import json
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
# The names a catalog uses in cpu_platforms and backend_platforms, by the start of the package's name.
SYSTEMS = {"linux-x64": "linux-x86_64", "linux-arm64": "linux-arm64", "macos-arm64": "darwin-arm64",
           "windows-x64": "windows", "android-arm64": "android-arm64"}


# Known gaps (issue #392): (package, model, precision), one per line. Delete your own lines when they run there; the
# test fails until you do. Keep the blank lines: they let pull requests delete neighbouring entries without a conflict.
GAPS = {
    ("linux-x64-cpu", "ast-audioset", "q8_0"),

    ("linux-x64-cpu", "chatterbox-turbo", "f32"),
    ("linux-x64-cpu", "chatterbox-turbo", "bf16"),
    ("linux-x64-cpu", "chatterbox-turbo", "f16"),
    ("linux-x64-cpu", "chatterbox-turbo", "q4_k"),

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

    ("windows-x64-cuda", "kitten-tts-2-gguf", "ternary"),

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


class PackageModelsTest(unittest.TestCase):
    def test_every_precision_has_an_engine(self):
        packaging = json.loads((ROOT / "packaging" / "runners.json").read_text(encoding="utf-8"))
        catalog = [json.loads(path.read_text(encoding="utf-8")) for path in (ROOT / "models" / "catalog").glob("*.json")]
        self.assertLessEqual({platform for platform, _, _ in GAPS}, set(packaging["platforms"]))
        for platform in packaging["platforms"]:
            with self.subTest(platform=platform):
                listed = {(model, precision) for package, model, precision in GAPS if package == platform}
                self.assertEqual(gaps(packaging, catalog, platform), listed)


if __name__ == "__main__":
    unittest.main()
