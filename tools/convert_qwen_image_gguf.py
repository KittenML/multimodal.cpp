#!/usr/bin/env python3
"""Convert the publisher's Qwen Image 2.1 Safetensors into one GGUF file per component.

Tensor bytes, names and dtypes are copied unchanged (BF16 stays BF16, F32 stays F32), so the native loaders see
the same numbers as before. Extents follow GGML order; tensors with more than four axes fold the outer axes into
the fourth, as the Safetensors loader does. Standard library only.

    python3 tools/convert_qwen_image_gguf.py ASSETS_DIR   # writes ASSETS_DIR/{text_encoder,transformer,vae}.gguf
"""
import json
import math
import struct
import sys
from pathlib import Path

COMPONENTS = {
    "text_encoder": "text_encoder/model.safetensors.index.json",
    "transformer": "transformer/diffusion_pytorch_model.safetensors.index.json",
    "vae": "vae/diffusion_pytorch_model.safetensors",
}
GGML_TYPES = {"F32": 0, "F16": 1, "BF16": 30}
ELEMENT_BYTES = {"F32": 4, "F16": 2, "BF16": 2}
ALIGNMENT = 32
MAX_NAME = 63  # GGML_MAX_NAME 64 including the terminator


def text(value):
    data = value.encode()
    return struct.pack("<Q", len(data)) + data


def safetensors_tensors(source):
    """Yields (name, dtype, shape, shard path, absolute offset, byte count) for every tensor of the component."""
    if source.suffix == ".json" and not source.exists():  # a component in one file has no index (Turbo's text encoder)
        source = source.with_name(source.name.removesuffix(".index.json"))
    shards = sorted(set(json.loads(source.read_text())["weight_map"].values())) if source.suffix == ".json" else [source.name]
    for shard in shards:
        path = source.parent / shard
        with path.open("rb") as file:
            length = struct.unpack("<Q", file.read(8))[0]
            header = json.loads(file.read(length))
        for name, spec in header.items():
            if name == "__metadata__":
                continue
            start, end = spec["data_offsets"]
            yield name, spec["dtype"], spec["shape"], path, 8 + length + start, end - start


def ggml_extents(shape):
    extents = list(reversed(shape)) or [1]
    return extents[:3] + [math.prod(extents[3:])] if len(extents) > 4 else extents


def convert(source, destination, component, revision):
    tensors = sorted(safetensors_tensors(source))
    header = bytearray(b"GGUF" + struct.pack("<IQQ", 3, len(tensors), 3))
    for key, value in (("general.architecture", "qwen-image-2.1"), ("qwen_image.component", component),
                       ("general.source.revision", revision)):
        header += text(key) + struct.pack("<I", 8) + text(value)
    offset = 0
    for name, dtype, shape, _path, _start, count in tensors:
        if dtype not in GGML_TYPES or len(name.encode()) > MAX_NAME:
            raise ValueError(f"cannot store {name} ({dtype}) in GGUF")
        extents = ggml_extents(shape)
        if math.prod(extents) * ELEMENT_BYTES[dtype] != count:
            raise ValueError(f"{name} byte count does not match its shape")
        header += text(name) + struct.pack("<I", len(extents)) + struct.pack(f"<{len(extents)}Q", *extents)
        header += struct.pack("<IQ", GGML_TYPES[dtype], offset)
        offset += -(-count // ALIGNMENT) * ALIGNMENT
    header += bytes(-len(header) % ALIGNMENT)
    partial = destination.with_suffix(".gguf.partial")
    with partial.open("wb") as out:
        out.write(header)
        for name, _dtype, _shape, path, start, count in tensors:
            with path.open("rb") as file:
                file.seek(start)
                remaining = count
                while remaining:
                    chunk = file.read(min(remaining, 64 << 20))
                    if not chunk:
                        raise ValueError(f"{path} ended inside {name}")
                    out.write(chunk)
                    remaining -= len(chunk)
            out.write(bytes(-count % ALIGNMENT))
    partial.rename(destination)
    return len(tensors)


def convert_pack(assets, revision="unknown"):
    assets = Path(assets)
    return {name: convert(assets / source, assets / f"{name}.gguf", name, revision) for name, source in COMPONENTS.items()}


if __name__ == "__main__":
    if len(sys.argv) not in (2, 3):
        sys.exit(__doc__)
    print(json.dumps(convert_pack(*sys.argv[1:])))
