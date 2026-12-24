#!/usr/bin/env python3
"""Convert the publisher's Z-Image Turbo Safetensors into one GGUF file per component.

    python3 tools/convert_z_image_gguf.py MODEL_DIR OUT_DIR [--dtype bf16|f32|f16]

--dtype sets the transformer's and the text encoder's matrices (default bf16, the publisher's dtype). Vectors (norm
scales, biases, pad tokens) are stored as F32. The VAE keeps its own dtype. Quantize the outputs further with
vc-gguf-quantize, from the BF16 file, keeping the matrices stable-diffusion.cpp keeps in BF16:

    vc-gguf-quantize OUT_DIR/z-image-turbo-bf16.gguf OUT_DIR/z-image-turbo-q8_0.gguf q8_0 \\
        --keep t_embedder --keep x_embedder --keep final_layer

One change to the values' order: the transformer's query and key outputs go from adjacent rotary pairs (0 1)(2 3)...
to half-split pairs (0 64)(1 65)..., so the rows of to_q and to_k and the elements of norm_q and norm_k move alike.
Needs numpy.
"""
import argparse
import json
import struct
from pathlib import Path

import numpy as np

REVISION = "f332072aa78be7aecdf3ee76d5c247082da564a6"
COMPONENTS = {
    "transformer": "transformer/diffusion_pytorch_model.safetensors.index.json",
    "text_encoder": "text_encoder/model.safetensors.index.json",
    "vae": "vae/diffusion_pytorch_model.safetensors",
}
NAMES = {"z-image-turbo": "transformer", "z-image-turbo-text-encoder": "text_encoder", "z-image-turbo-vae": "vae"}
GGML_TYPES = {"F32": 0, "F16": 1, "BF16": 30}
ALIGNMENT = 32
HEAD = 128


def text(value):
    data = value.encode()
    return struct.pack("<Q", len(data)) + data


def safetensors_tensors(source):
    """Yields (name, dtype, shape, shard path, absolute offset, byte count) for every tensor of the component."""
    shards = sorted(set(json.loads(source.read_text())["weight_map"].values())) if source.suffix == ".json" else [source.name]
    for shard in shards:
        path = source.parent / shard
        with path.open("rb") as file:
            length = struct.unpack("<Q", file.read(8))[0]
            header = json.loads(file.read(length))
        for name, spec in header.items():
            if name != "__metadata__":
                start, end = spec["data_offsets"]
                yield name, spec["dtype"], spec["shape"], path, 8 + length + start, end - start


def to_f32(raw, dtype):
    if dtype == "BF16":
        return (np.frombuffer(raw, "<u2").astype("<u4") << 16).view("<f4")
    return np.frombuffer(raw, {"F32": "<f4", "F16": "<f2"}[dtype]).astype("<f4")


def from_f32(values, dtype):
    if dtype == "BF16":  # round to nearest, ties to even
        bits = values.view("<u4").astype("<u8")
        return ((bits + 0x7FFF + ((bits >> 16) & 1)) >> 16).astype("<u2")
    return values.astype({"F32": "<f4", "F16": "<f2"}[dtype])


def half_split(width):
    """order[new row] = old row."""
    head = np.concatenate([np.arange(0, HEAD, 2), np.arange(1, HEAD, 2)])
    return np.concatenate([head + first for first in range(0, width, HEAD)])


def convert(source, destination, component, dtype, tokenizer):
    plan = []
    for name, stored, shape, path, start, count in sorted(safetensors_tensors(source)):
        target = stored if component == "vae" else (dtype if len(shape) > 1 and "pad_token" not in name else "F32")
        permute = component == "transformer" and any(f".{part}." in name for part in ("to_q", "to_k", "norm_q", "norm_k"))
        extents = list(reversed(shape))
        plan.append((name.removeprefix("model."), stored, target, shape, extents, path, start, count, permute))
    metadata = [("general.architecture", "z-image"), ("z_image.component", component), ("general.source.revision", REVISION)]
    if component == "text_encoder":
        metadata.append(("tokenizer.huggingface.json", tokenizer.read_text()))
    header = bytearray(b"GGUF" + struct.pack("<IQQ", 3, len(plan), len(metadata)))
    for key, value in metadata:
        header += text(key) + struct.pack("<I", 8) + text(value)
    offset = 0
    for name, _stored, target, shape, extents, *_ in plan:
        size = int(np.prod(shape)) * (4 if target == "F32" else 2)
        header += text(name) + struct.pack("<I", len(extents)) + struct.pack(f"<{len(extents)}Q", *extents)
        header += struct.pack("<IQ", GGML_TYPES[target], offset)
        offset += -(-size // ALIGNMENT) * ALIGNMENT
    header += bytes(-len(header) % ALIGNMENT)
    partial = destination.with_name(destination.name + ".partial")
    with partial.open("wb") as out:
        out.write(header)
        for _name, stored, target, shape, _extents, path, start, count, permute in plan:
            with path.open("rb") as file:
                file.seek(start)
                raw = file.read(count)
            if len(raw) != count:
                raise ValueError(f"{path} ended early")
            if permute:
                rows = np.frombuffer(raw, "<u2" if stored == "BF16" else {"F32": "<u4", "F16": "<u2"}[stored])
                rows = rows.reshape(shape)
                raw = rows[half_split(shape[0])].tobytes()
            data = raw if stored == target else from_f32(to_f32(raw, stored), target).tobytes()
            out.write(data)
            out.write(bytes(-len(data) % ALIGNMENT))
    partial.rename(destination)
    return len(plan)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("model", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--dtype", choices=("bf16", "f32", "f16"), default="bf16")
    parser.add_argument("--only", choices=tuple(NAMES), action="append")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    for name, component in NAMES.items():
        if args.only and name not in args.only:
            continue
        suffix = "bf16" if component == "vae" else args.dtype
        destination = args.out / f"{name}-{suffix}.gguf"
        tensors = convert(args.model / COMPONENTS[component], destination, component, args.dtype.upper(),
                          args.model / "tokenizer/tokenizer.json")
        print(destination, tensors, destination.stat().st_size)
