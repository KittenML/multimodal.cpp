#!/usr/bin/env python3
"""Convert the publisher's Qwen-Image-Edit Safetensors into one GGUF file per component.

    python3 tools/convert_qwen_image_edit_gguf.py ASSETS_DIR OUT_DIR [--type bf16|f16|f32] [--only COMPONENT]...

ASSETS_DIR is a snapshot of Qwen/Qwen-Image-Edit-2511; OUT_DIR gets transformer.gguf, text_encoder.gguf and vae.gguf.
Tensor names are the publisher's. Matrices are stored as --type (bf16 copies the publisher's bytes); vectors as F32,
which is exact. The language model's output head is left out. The VAE only ever sees one picture, so each of its causal
3D convolutions keeps the one slice over time that acts on it and its convolutions over time are left out; it is stored
in F32. The tokenizer goes into text_encoder.gguf. Needs numpy.
"""
import argparse
import json
import struct
from pathlib import Path

import numpy as np

GGML_TYPES = {"F32": 0, "F16": 1, "BF16": 30}
ALIGNMENT = 32
MAX_NAME = 63  # GGML_MAX_NAME 64 including the terminator
INDEXES = {
    "transformer": "transformer/diffusion_pytorch_model.safetensors.index.json",
    "text_encoder": "text_encoder/model.safetensors.index.json",
    "vae": "vae/diffusion_pytorch_model.safetensors",
}


def safetensors_tensors(source):
    """Yields (name, dtype, shape, shard path, absolute offset, byte count) for every tensor of the component."""
    if source.suffix == ".json":
        shards = sorted(set(json.loads(source.read_text())["weight_map"].values()))
    else:
        shards = [source.name]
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


def read(path, offset, count):
    with path.open("rb") as file:
        file.seek(offset)
        data = file.read(count)
    if len(data) != count:
        raise ValueError(f"{path} ended early")
    return data


def as_float32(data, dtype):
    if dtype == "BF16":
        return (np.frombuffer(data, "<u2").astype("<u4") << 16).view("<f4")
    return np.frombuffer(data, {"F32": "<f4", "F16": "<f2"}[dtype]).astype("<f4")


def plan(component, name, dtype, shape, weight_type):
    """(stored type, stored shape, transform of the publisher's array) or None to leave the tensor out."""
    if component == "text_encoder" and name.startswith("lm_head."):
        return None
    if component == "vae":
        if ".time_conv." in name:
            return None
        if len(shape) == 5:  # [out, in, time, height, width]: the slice that sees the present frame
            return "F32", [shape[0], shape[1], shape[3], shape[4]], lambda a: a.reshape(shape)[:, :, -1]
        if name.endswith(".gamma"):
            return "F32", [shape[0]], None
        return "F32", shape, None
    if name == "visual.patch_embed.proj.weight":  # [out, 3, 2 frames, 14, 14] as a matrix over flattened patches
        shape = [shape[0], int(np.prod(shape[1:]))]
    if len(shape) == 1:
        return "F32", shape, None
    return weight_type or dtype, shape, None


def text(value):
    data = value.encode()
    return struct.pack("<Q", len(data)) + data


def convert(assets, out, component, weight_type):
    selected = []
    for name, dtype, shape, path, start, count in sorted(safetensors_tensors(assets / INDEXES[component])):
        chosen = plan(component, name, dtype, shape, weight_type)
        if chosen is None:
            continue
        stored, stored_shape, transform = chosen
        if len(name.encode()) > MAX_NAME or len(stored_shape) > 4 or stored not in GGML_TYPES:
            raise ValueError(f"cannot store {name} {stored_shape} ({stored}) in GGUF")
        size = int(np.prod(stored_shape)) * (4 if stored == "F32" else 2)
        selected.append((name, dtype, path, start, count, stored, stored_shape, transform, size))

    metadata = [("general.architecture", "qwen-image-edit"), ("qwen_image_edit.component", component)]
    if component == "text_encoder":
        metadata.append(("tokenizer.huggingface.json", (assets / "processor/tokenizer.json").read_text()))
    header = bytearray(b"GGUF" + struct.pack("<IQQ", 3, len(selected), len(metadata)))
    for key, value in metadata:
        header += text(key) + struct.pack("<I", 8) + text(value)
    offset = 0
    for name, _dtype, _path, _start, _count, stored, shape, _transform, size in selected:
        extents = list(reversed(shape))
        header += text(name) + struct.pack("<I", len(extents)) + struct.pack(f"<{len(extents)}Q", *extents)
        header += struct.pack("<IQ", GGML_TYPES[stored], offset)
        offset += -(-size // ALIGNMENT) * ALIGNMENT
    header += bytes(-len(header) % ALIGNMENT)

    destination = out / f"{component}.gguf"
    partial = destination.with_suffix(".gguf.partial")
    with partial.open("wb") as file:
        file.write(header)
        for name, dtype, path, start, count, stored, _shape, transform, size in selected:
            data = read(path, start, count)
            if transform is not None:
                data = transform(as_float32(data, dtype)).astype("<f4").tobytes()
            elif stored != dtype:
                values = as_float32(data, dtype)
                if stored == "F16":
                    if np.abs(values).max() > 65504:
                        raise ValueError(f"{name} does not fit in F16")
                    data = values.astype("<f2").tobytes()
                elif stored == "F32":
                    data = values.tobytes()
                else:
                    raise ValueError(f"cannot turn {name} from {dtype} into {stored}")
            if len(data) != size:
                raise ValueError(f"{name} has {len(data)} bytes, not {size}")
            file.write(data)
            file.write(bytes(-size % ALIGNMENT))
    partial.rename(destination)
    return len(selected)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("assets", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--type", choices=["bf16", "f16", "f32"], default="bf16")
    parser.add_argument("--only", action="append", choices=sorted(INDEXES))
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    weight_type = None if args.type == "bf16" else args.type.upper()
    components = args.only or list(INDEXES)
    print(json.dumps({name: convert(args.assets, args.out, name, weight_type) for name in components}))


if __name__ == "__main__":
    main()
