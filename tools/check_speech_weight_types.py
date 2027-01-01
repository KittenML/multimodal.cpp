#!/usr/bin/env python3
"""check_speech_weight_types.py LIBSPEECH MODEL...: every CPU precision in each model's catalog entry is readable.

Each probe is a GGUF with the identity keys and no tensor. The library reads the weight type before it looks
for tensors, so a type it knows ends in "holds no tensor" and any other answer is a failure.
"""
import ctypes
import json
from pathlib import Path
import struct
import sys
import tempfile

ROOT = Path(__file__).resolve().parent.parent
FILE_TYPES = {"f32": 0, "f16": 1, "q8_0": 7, "q4_k": 14, "bf16": 32}  # general.file_type of each precision
FAMILIES = {  # architecture, speech.layout, speech.language_use, other keys
    "parakeet": ("fastconformer", 4, "checked", {"fastconformer.decoder.kind": "tdt"}),
    "parakeet-ultra": ("fastconformer", 4, "checked", {"fastconformer.decoder.kind": "tdt"}),
    "qwen3-asr": ("qwen3-asr", 1, "steers", {}),
}


def text(value):
    data = value.encode()
    return struct.pack("<Q", len(data)) + data


def probe(model, file_type):
    architecture, layout, language_use, extra = FAMILIES[model]
    keys = {f"general.{name}": "probe" for name in ("name", "organization", "basename", "size_label", "license")}
    keys.update({"general.architecture": architecture, "general.source.repo_url": "https://example.invalid/probe",
                 "general.source.url": "https://example.invalid/probe/tree/0", "speech.task": "recognition",
                 "speech.language_use": language_use, "general.languages": ["en"], **extra})
    numbers = {"speech.layout": layout, "speech.sample_rate": 16000, "general.file_type": file_type}
    items = []
    for name, value in keys.items():
        if isinstance(value, list):  # array (9) of strings (8)
            items.append(text(name) + struct.pack("<IIQ", 9, 8, len(value)) + b"".join(map(text, value)))
        else:
            items.append(text(name) + struct.pack("<I", 8) + text(value))
    items += [text(name) + struct.pack("<II", 4, value) for name, value in numbers.items()]  # uint32 (4)
    return b"GGUF" + struct.pack("<IQQ", 3, 0, len(items)) + b"".join(items)


def main(library, models):
    speech = ctypes.CDLL(library)
    speech.speech_model_info_open.argtypes = [ctypes.c_char_p, ctypes.POINTER(ctypes.c_void_p)]
    speech.speech_last_error.restype = ctypes.c_char_p
    failed = []
    with tempfile.TemporaryDirectory() as directory:
        for model in models:
            catalog = json.loads((ROOT / "models/catalog" / f"{model}.json").read_text(encoding="utf-8"))
            for precision, entry in catalog["precisions"].items():
                if "cpu" not in entry["backends"]:
                    continue
                path = Path(directory) / f"{model}-{precision}.gguf"
                path.write_bytes(probe(model, FILE_TYPES[precision]))
                status = speech.speech_model_info_open(str(path).encode(), ctypes.byref(ctypes.c_void_p()))
                error = speech.speech_last_error().decode(errors="replace") if status else "opened"
                if "the file holds no tensor" not in error:
                    failed.append(f"{model}:{precision}: {error}")
                else:
                    print(f"{model}:{precision} readable")
    if failed:
        sys.exit("\n".join(failed))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2:])
