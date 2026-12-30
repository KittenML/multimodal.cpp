#!/usr/bin/env python3
"""Convert the publisher's Wan text-to-video weights into GGUF files: Wan-AI/Wan2.1-T2V-1.3B, or
Wan-AI/Wan2.2-T2V-A14B with its high-noise and low-noise transformers.

    python3 tools/convert_wan_gguf.py MODEL_DIR OUT_DIR [--dtype bf16|f32|f16]
        [--only transformer|vae|tokenizer]

Writes the transformers, the VAE and the umT5 tokenizer. --dtype sets the matrices and convolution kernels (default
bf16; the publisher stores the transformer and the VAE in FP32, and runs the transformer in BF16). Vectors and the patch
embedding stay F32. Tensor names and shapes are the publisher's, as stable-diffusion.cpp reads them too.
Quantize a transformer further with vc-gguf-quantize, from the BF16 file:

    vc-gguf-quantize OUT_DIR/wan2.1-t2v-1.3b-bf16.gguf OUT_DIR/wan2.1-t2v-1.3b-q8_0.gguf q8_0 \\
        --keep modulation --keep text_embedding --keep time_embedding --keep time_projection --keep head

The text encoder files are the umT5-XXL GGUF files that Wan2.2 TI2V-5B uses, and both models use the same VAE. Needs
numpy, and torch for the VAE.
"""
import argparse
import json
import struct
from pathlib import Path

import numpy as np

from convert_z_image_gguf import ALIGNMENT, GGML_TYPES, from_f32, safetensors_tensors, text, to_f32

REVISION = {"wan2.1-t2v-1.3b": "37ec512624d61f7aa208f7ea8140a131f93afc9a",
            "wan2.2-t2v-a14b": "c8c270b13ee05bfa474194ac9fb07a5868a97cea"}
UINT32, INT32, FLOAT32, BOOL, STRING, ARRAY = 4, 5, 6, 7, 8, 9


def value_bytes(kind, value):
    if kind == STRING:
        return text(value)
    return struct.pack({UINT32: "<I", INT32: "<i", FLOAT32: "<f", BOOL: "<?"}[kind], value)


def write(destination, metadata, tensors):
    """metadata: (key, kind, value) or (key, ARRAY, (element kind, values)). tensors: (name, dtype, extents, bytes())."""
    header = bytearray(b"GGUF" + struct.pack("<IQQ", 3, len(tensors), len(metadata)))
    for key, kind, value in metadata:
        header += text(key) + struct.pack("<I", kind)
        if kind == ARRAY:
            element, values = value
            header += struct.pack("<IQ", element, len(values)) + b"".join(value_bytes(element, v) for v in values)
        else:
            header += value_bytes(kind, value)
    offset = 0
    for name, dtype, extents, _ in tensors:
        size = int(np.prod(extents)) * (4 if dtype == "F32" else 2)
        header += text(name) + struct.pack("<I", len(extents)) + struct.pack(f"<{len(extents)}Q", *extents)
        header += struct.pack("<IQ", GGML_TYPES[dtype], offset)
        offset += -(-size // ALIGNMENT) * ALIGNMENT
    header += bytes(-len(header) % ALIGNMENT)
    partial = destination.with_name(destination.name + ".partial")
    with partial.open("wb") as out:
        out.write(header)
        for name, dtype, extents, produce in tensors:
            data = produce()
            if len(data) != int(np.prod(extents)) * (4 if dtype == "F32" else 2):
                raise ValueError(f"{name}: wrong size")
            out.write(data)
            out.write(bytes(-len(data) % ALIGNMENT))
    partial.replace(destination)
    print(destination, len(tensors), destination.stat().st_size)


def stored_as(name, shape, dtype):
    """Matrices and convolution kernels take dtype; vectors, modulations and the patch embedding stay FP32."""
    matrix = sum(extent > 1 for extent in shape) > 1
    return dtype if matrix and "modulation" not in name and "patch_embedding" not in name else "F32"


def extents_of(shape):
    """ggml order (fastest first). A 3D kernel [out, in, t, h, w] is [w, h, t, in * out]: ggml stops at four."""
    if len(shape) == 5:
        return [shape[4], shape[3], shape[2], shape[1] * shape[0]]
    return list(reversed(shape))


def converted(raw, stored, target):
    return raw if stored == target else from_f32(to_f32(raw, stored), target).tobytes()


def read(path, start, count):
    with path.open("rb") as file:
        file.seek(start)
        raw = file.read(count)
    if len(raw) != count:
        raise ValueError(f"{path} ended early")
    return raw


def transformer(folder, out, dtype, name_of_file, revision):
    source = folder / "diffusion_pytorch_model.safetensors"
    if not source.exists():
        source = folder / "diffusion_pytorch_model.safetensors.index.json"
    tensors = []
    for name, stored, shape, path, start, count in sorted(safetensors_tensors(source)):
        target = stored_as(name, shape, dtype)
        tensors.append(("model.diffusion_model." + name, target, extents_of(shape),
                        lambda p=path, s=start, c=count, a=stored, b=target: converted(read(p, s, c), a, b)))
    metadata = [("general.architecture", STRING, "wan"), ("general.source.revision", STRING, revision)]
    write(out / f"{name_of_file}-{dtype.lower()}.gguf", metadata, tensors)


def vae(model, out, dtype):
    import torch  # the publisher ships the VAE as a PyTorch checkpoint

    state = torch.load(model / "Wan2.1_VAE.pth", map_location="cpu", weights_only=True)
    tensors = []
    for name, tensor in sorted(state.items()):
        target = stored_as(name, tensor.shape, dtype)
        tensors.append(("first_stage_model." + name, target, extents_of(list(tensor.shape)),
                        lambda t=tensor, b=target: from_f32(t.float().contiguous().numpy().reshape(-1), b).tobytes()))
    write(out / f"wan2.1-vae-{dtype.lower()}.gguf", [("general.architecture", STRING, "wan-vae")], tensors)


def varint(data, at):
    value = shift = 0
    while True:
        byte = data[at]
        at += 1
        value |= (byte & 0x7F) << shift
        if byte < 0x80:
            return value, at
        shift += 7


def fields(data):
    """(field number, value) of one protobuf message."""
    at = 0
    while at < len(data):
        key, at = varint(data, at)
        wire = key & 7
        if wire == 0:
            value, at = varint(data, at)
        else:
            length = {1: 8, 5: 4}.get(wire)
            if wire == 2:
                length, at = varint(data, at)
            if length is None:
                raise ValueError("unexpected protobuf wire type")
            value, at = data[at:at + length], at + length
        yield key >> 3, value


def tokenizer(model, out):
    pieces, scores, types = [], [], []
    for number, message in fields((model / "google/umt5-xxl/spiece.model").read_bytes()):
        if number == 1:  # repeated SentencePiece {piece = 1, score = 2, type = 3}
            piece = dict(fields(message))
            pieces.append(piece.get(1, b"").decode())
            scores.append(struct.unpack("<f", piece.get(2, bytes(4)))[0])
            types.append(piece.get(3, 1))
    write(out / "umt5-xxl-tokenizer.gguf",
          [("general.architecture", STRING, "t5-tokenizer"), ("tokenizer.ggml.model", STRING, "t5"),
           ("tokenizer.ggml.tokens", ARRAY, (STRING, pieces)), ("tokenizer.ggml.scores", ARRAY, (FLOAT32, scores)),
           ("tokenizer.ggml.token_type", ARRAY, (INT32, types))], [])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("model", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--dtype", choices=("bf16", "f32", "f16"), default="bf16")
    parser.add_argument("--only", choices=("transformer", "vae", "tokenizer"), action="append")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    parts = args.only or ["transformer", "vae", "tokenizer"]
    if "transformer" in parts:
        if (args.model / "high_noise_model").is_dir():
            model, experts = "wan2.2-t2v-a14b", [("high_noise_model", "-high-noise"), ("low_noise_model", "-low-noise")]
        else:
            width = json.loads((args.model / "config.json").read_text())["dim"]
            model, experts = "wan2.1-t2v-" + {1536: "1.3b", 5120: "14b"}[width], [(".", "")]
        for folder, suffix in experts:
            transformer(args.model / folder, args.out, args.dtype.upper(), model + suffix, REVISION.get(model, ""))
    if "vae" in parts:
        vae(args.model, args.out, args.dtype.upper())
    if "tokenizer" in parts:
        tokenizer(args.model, args.out)

