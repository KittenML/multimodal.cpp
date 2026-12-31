#!/usr/bin/env python3
"""Convert the publisher's MOSS-Image Safetensors into one GGUF file per component.

    python3 tools/convert_moss_image_gguf.py MODEL_DIR OUT_DIR [--dtype bf16|f32|f16]

--dtype sets the transformer's and the text encoder's matrices (default bf16, the publisher's dtype). Vectors are stored
as F32, the VAE keeps its own dtype and the word embeddings stay as published. Quantize the outputs further with
vc-gguf-quantize, from the BF16 file.

Two changes to what is stored, both of which the publisher's code applies when it runs:
- the text encoder's layer norms multiply by 1 + weight, so that sum is stored;
- the causal convolution's weights [channels, 1, 4] are stored as [4, channels], one row for each tap.
Only the text encoder's language model is converted: text to image does not read the vision tower. Needs numpy.
"""
import argparse
import json
import struct
from pathlib import Path

import numpy as np

REVISION = "f972bd4b4b9e3852133cc5da954d87bc32cd8fb9"
COMPONENTS = {
    "transformer": "transformer/diffusion_pytorch_model.safetensors.index.json",
    "text_encoder": "text_encoder/model.safetensors.index.json",
    "vae": "vae/diffusion_pytorch_model.safetensors",
}
NAMES = {"moss-image-sft": "transformer", "moss-image-sft-text-encoder": "text_encoder", "moss-image-sft-vae": "vae"}
GGML_TYPES = {"F32": 0, "F16": 1, "BF16": 30}
BYTES = {"F32": 4, "F16": 2, "BF16": 2}
ONE_PLUS = ("input_layernorm.weight", "post_attention_layernorm.weight", "q_norm.weight", "k_norm.weight")
ALIGNMENT = 32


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


def convert(source, destination, component, dtype, tokenizer):
    plan = []
    for name, stored, shape, path, start, count in sorted(safetensors_tensors(source)):
        if stored == "I64" or name == "rope.bands":  # batch-norm counter; a constant the code derives
            continue
        if component == "text_encoder":
            if not name.startswith("language_model."):
                continue
            name = name.removeprefix("language_model.")
        one_plus = component == "text_encoder" and (name == "norm.weight" or name.endswith(ONE_PLUS))
        taps = component == "text_encoder" and name.endswith("conv1d.weight")
        final_shape = [shape[2], shape[0]] if taps else shape
        if component == "vae" or name == "embed_tokens.weight":
            target = stored
        else:
            target = dtype if len(final_shape) > 1 and not taps else "F32"
        plan.append((name, stored, target, shape, final_shape, path, start, count, one_plus, taps))
    metadata = [("general.architecture", "moss-image"), ("moss_image.component", component),
                ("general.source.revision", REVISION), ("general.license", "apache-2.0")]
    if component == "text_encoder":
        metadata.append(("tokenizer.huggingface.json", tokenizer.read_text()))
    header = bytearray(b"GGUF" + struct.pack("<IQQ", 3, len(plan), len(metadata)))
    for key, value in metadata:
        header += text(key) + struct.pack("<I", 8) + text(value)
    offset = 0
    for name, _stored, target, _shape, final_shape, *_ in plan:
        extents = list(reversed(final_shape))
        header += text(name) + struct.pack("<I", len(extents)) + struct.pack(f"<{len(extents)}Q", *extents)
        header += struct.pack("<IQ", GGML_TYPES[target], offset)
        offset += -(-int(np.prod(final_shape)) * BYTES[target] // ALIGNMENT) * ALIGNMENT
    header += bytes(-len(header) % ALIGNMENT)
    partial = destination.with_name(destination.name + ".partial")
    with partial.open("wb") as out:
        out.write(header)
        for _name, stored, target, shape, _final, path, start, count, one_plus, taps in plan:
            with path.open("rb") as file:
                file.seek(start)
                raw = file.read(count)
            if len(raw) != count:
                raise ValueError(f"{path} ended early")
            if one_plus:
                data = from_f32((1.0 + to_f32(raw, stored)).astype("<f4"), target).tobytes()
            elif taps:
                values = to_f32(raw, stored).reshape(shape[0], shape[2]).T
                data = from_f32(np.ascontiguousarray(values), target).tobytes()
            elif stored == target:
                data = raw
            else:
                data = from_f32(to_f32(raw, stored), target).tobytes()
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
        suffix = "f32" if component == "vae" else args.dtype
        destination = args.out / f"{name}-{suffix}.gguf"
        tensors = convert(args.model / COMPONENTS[component], destination, component, args.dtype.upper(),
                          args.model / "tokenizer/tokenizer.json")
        print(destination, tensors, destination.stat().st_size)
