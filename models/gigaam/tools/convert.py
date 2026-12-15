#!/usr/bin/env python3
"""Losslessly pack the pinned ai-sage/GigaAM-v3 e2e_rnnt checkpoint for native port development."""

import argparse
from collections import OrderedDict
from hashlib import file_digest
from io import BytesIO
from math import prod
from pathlib import Path
import pickle
import struct
import tempfile
from zipfile import ZipFile

REVISION = "7655ad717f8122257385bb4b2f373db3697e8680"
INPUTS = {
    "pytorch_model.bin": "afc6dcbae8320ea56f2cddebc0f13fbf62c9d59b6ddcad899782623c8610826a",
    "tokenizer.model": "828c12c991019eef952a960661f25a92d6ad279591e2ea466b4aeddf1d20a18a",
    "config.json": "02361ba9cafd6c3ec66fcdd73494c3b562a60eb2a2d1b13f3cb04ae440d93e52",
}
ALIGN = 32


def verify(stream, expected):
    digest = file_digest(stream, "sha256").hexdigest()
    if digest != expected:
        raise ValueError(f"{stream.name}: SHA-256 mismatch (got {digest}, expected {expected})")
    stream.seek(0)


def tensor(storage, offset, shape, stride, _grad, _hooks):
    kind, member, elements = storage
    count, width = prod(shape), (4 if kind == 0 else 2)
    if not 1 <= len(shape) <= 4 or min(shape) < 1:
        raise ValueError(f"{member}: unsupported tensor shape {shape}")
    expected_stride = tuple(prod(shape[i + 1:]) for i in range(len(shape)))
    if offset != 0 or count > elements or stride != expected_stride:
        raise ValueError(f"{member}: expected a contiguous tensor at the start of its storage")
    return kind, member, shape, count * width, elements * width


class Checkpoint(pickle.Unpickler):
    # The pinned state dict uses these four symbols. Resolve storage descriptors
    # and tensor metadata locally without importing or executing publisher code.
    def find_class(self, module, name):
        allowed = {
            ("collections", "OrderedDict"): OrderedDict,
            ("torch._utils", "_rebuild_tensor_v2"): tensor,
            ("torch", "FloatStorage"): 0,
            ("torch", "HalfStorage"): 1,
        }
        try:
            return allowed[module, name]
        except KeyError:
            raise pickle.UnpicklingError(f"unexpected checkpoint symbol {module}.{name}") from None

    def persistent_load(self, descriptor):
        tag, kind, key, location, elements = descriptor
        if tag != "storage" or kind not in (0, 1) or not key.isascii() or not key.isdecimal() or location != "cpu":
            raise pickle.UnpicklingError(f"unsupported storage descriptor {descriptor!r}")
        return kind, f"pytorch_model/data/{key}", elements


def string(data):
    data = data.encode() if isinstance(data, str) else data
    return struct.pack("<Q", len(data)) + data


def write_gguf(archive, output, config, tokenizer):
    if archive.read("pytorch_model/byteorder") != b"little":
        raise ValueError("expected little-endian checkpoint storage")
    tensors = Checkpoint(BytesIO(archive.read("pytorch_model/data.pkl"))).load()
    if len(tensors) != 561:
        raise ValueError(f"expected 561 tensors, got {len(tensors)}")
    fields = {
        "general.architecture": "gigaam",
        "general.name": "GigaAM v3 E2E RNN-T",
        "general.source.repo_url": "https://huggingface.co/ai-sage/GigaAM-v3",
        "general.source.revision": REVISION,
        "gigaam.converter_version": "1",
        "gigaam.publisher.config": config,
        **{f"gigaam.publisher.sha256.{name}": digest for name, digest in INPUTS.items()},
    }
    header = bytearray(b"GGUF" + struct.pack("<IQQ", 3, len(tensors), len(fields) + 1))
    for key, value in fields.items():
        header += string(key) + struct.pack("<I", 8) + string(value)
    header += string("gigaam.tokenizer.sentencepiece") + struct.pack("<IIQ", 9, 0, len(tokenizer)) + tokenizer

    offset = 0
    for name, (kind, member, shape, size, storage_size) in tensors.items():
        # Drop the common Hugging Face module prefix to fit GGML_MAX_NAME.
        if not name.startswith("model.") or len(name.encode()) - len("model.") >= 64:
            raise ValueError(f"invalid GGUF tensor name {name}")
        if archive.getinfo(member).file_size != storage_size:
            raise ValueError(f"{name}: storage size does not match tensor shape")
        header += string(name.removeprefix("model.")) + struct.pack("<I", len(shape))
        header += struct.pack(f"<{len(shape)}QIQ", *reversed(shape), kind, offset)
        offset += size + (-size % ALIGN)

    output.write(header)
    output.write(bytes(-len(header) % ALIGN))
    for _, member, _, size, _ in tensors.values():
        # The 320-sample Hann window is a view of 321 stored values.
        output.write(memoryview(archive.read(member))[:size])
        output.write(bytes(-size % ALIGN))
    return [sum(item[0] == kind for item in tensors.values()) for kind in (0, 1)]


def convert(assets, destination):
    with (assets / "config.json").open("rb") as config, (assets / "tokenizer.model").open("rb") as tokenizer:
        verify(config, INPUTS["config.json"])
        verify(tokenizer, INPUTS["tokenizer.model"])
        config_bytes, tokenizer_bytes = config.read(), tokenizer.read()
    with (assets / "pytorch_model.bin").open("rb") as checkpoint:
        verify(checkpoint, INPUTS["pytorch_model.bin"])
        with tempfile.NamedTemporaryFile(dir=destination.parent, prefix=".gigaam-", delete=False) as output:
            temporary = Path(output.name)
            try:
                with ZipFile(checkpoint) as archive:
                    types = write_gguf(archive, output, config_bytes, tokenizer_bytes)
                output.close()
                temporary.replace(destination)
            finally:
                temporary.unlink(missing_ok=True)
    return types


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("assets", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    if args.output.suffix != ".gguf":
        parser.error("output must end in .gguf")
    try:
        types = convert(args.assets, args.output)
        with args.output.open("rb") as output:
            digest = file_digest(output, "sha256").hexdigest()
    except (OSError, ValueError, pickle.UnpicklingError) as error:
        parser.exit(1, f"{error}\n")
    print(f"{args.output}: {types[0]} F32 tensors, {types[1]} F16 tensors, SHA-256 {digest}")


if __name__ == "__main__":
    main()
