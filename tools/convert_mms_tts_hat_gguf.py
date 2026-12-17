#!/usr/bin/env python3
"""Convert the pinned Meta Haitian Creole MMS-TTS checkpoint to a local FP32 GGUF."""

import argparse
import hashlib
import json
import math
from pathlib import Path

from safetensors_to_gguf import string, tensors, write_gguf

PUBLISHER = "facebook/mms-tts-hat"
REVISION = "0ea3b8deddbce7014e3b830517c36b538c33df12"
INPUTS = {
    "model.safetensors": "115d7f7e97954bb7fddf5116758d73b442ba5a993aa5926eee897e8c6379c7cd",
    "config.json": "f631d3c86b510407d0be44686b21ca5bef2cd3fcba04360249a5003431c15bc8",
    "tokenizer_config.json": "1b33c0c7fb7e31fb17cc1d9f6410d75dbe0bad7fc26dfce1bf67152568c623e4",
    "special_tokens_map.json": "845f635933c404f060a1d7a2f4c4494bf4a91f8ebec99a41108778d026426dfc",
    "vocab.json": "abc495db1295a68f3b1ec5435ac33b4119da6c93da1b47a1fcd8a58ade82ff1a",
}


def sha256(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def convert(assets, destination):
    for name, expected in INPUTS.items():
        path = assets / name
        if destination.resolve() == path.resolve() or (
            destination.exists() and path.exists() and destination.samefile(path)
        ):
            raise ValueError(f"output would overwrite {name}")
        if sha256(path) != expected:
            raise ValueError(f"{name}: SHA-256 mismatch for {PUBLISHER}@{REVISION}")

    source = assets / "model.safetensors"
    chosen = []
    names = set()
    offset = 0
    base = 0
    for name, spec, path, base in sorted(tensors(source), key=lambda tensor: tensor[1]["data_offsets"]):
        packed_name = name.replace(".convs_pointwise.", ".convs_pw.")
        begin, end = spec["data_offsets"]
        shape = spec["shape"]
        if (len(packed_name.encode()) >= 64 or packed_name in names
                or spec["dtype"] != "F32" or not 1 <= len(shape) <= 4 or min(shape) <= 0
                or begin != offset or end - begin != math.prod(shape) * 4):
            raise ValueError(f"{name}: incompatible tensor descriptor")
        names.add(packed_name)
        chosen.append((packed_name, spec, path, base))
        offset = end
    if len(chosen) != 762 or offset != 36_283_440 * 4 or base + offset != source.stat().st_size:
        raise ValueError("unexpected MMS tensor count or payload size")

    metadata = {
        "general.architecture": "mms-vits",
        "general.name": PUBLISHER,
        "general.source.revision": REVISION,
        "general.license": "CC-BY-NC-4.0",
        "mms_vits.converter": "convert_mms_tts_hat_gguf.py/1",
        "mms_vits.precision": "f32",
        "mms_vits.distribution": "local-validation-only",
        "mms_vits.input_sha256": json.dumps(INPUTS, sort_keys=True),
        "mms_vits.tensor_rename": ".convs_pointwise. -> .convs_pw.",
    }
    for name in INPUTS:
        if name.endswith(".json"):
            metadata[f"mms_vits.{name}"] = (assets / name).read_bytes().decode("utf-8")
    write_gguf(destination, chosen, [(key, 8, string(value)) for key, value in metadata.items()])
    return {"tensors": len(chosen), "bytes": destination.stat().st_size, "sha256": sha256(destination)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("assets", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    if args.output.suffix != ".gguf":
        parser.error("output must end in .gguf")
    try:
        print(json.dumps(convert(args.assets, args.output), sort_keys=True))
    except (OSError, ValueError) as error:
        parser.exit(1, f"{error}\n")


if __name__ == "__main__":
    main()
