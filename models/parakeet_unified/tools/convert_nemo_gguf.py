#!/usr/bin/env python3
"""Stage a lossless, experimental F32 GGUF from the pinned NVIDIA NeMo archive."""

import argparse
from collections import OrderedDict
import hashlib
import io
import math
from pathlib import Path
import pickle
import shutil
import struct
import tarfile
import tempfile
import zipfile

REVISION = "fe53cd885760c96b6a5f51a0bfd362cb4584a98b"
SHA256 = "ec23ed9150c8fde49072c3e2d61678ab903dbcef389d658db833420cbc1da35b"
TOKENIZER = "c9e35cde64e14bdc87cf70d543842217_tokenizer.model"
VOCAB = "aa68b93b03344274b0c0e2a96333de24_tokenizer.vocab"
ARCH = "parakeet-unified-rnnt"
ALIGN = 32


def string(value):
    data = value.encode("utf-8")
    return struct.pack("<Q", len(data)) + data


def tensor_spec(storage, offset, shape, stride, requires_grad, hooks):
    dtype, key, size = storage
    count = math.prod(shape)
    expected_stride = tuple(math.prod(shape[i + 1:]) for i in range(len(shape)))
    if offset != 0 or count != size or stride != expected_stride or len(shape) > 4:
        raise ValueError(f"unsupported tensor storage layout in {key}")
    return dtype, key, shape


class CheckpointMetadata(pickle.Unpickler):
    # Decode the descriptor only. Never invoke PyTorch or reconstruct executable objects.
    def find_class(self, module, name):
        return {
            ("collections", "OrderedDict"): OrderedDict,
            ("torch._utils", "_rebuild_tensor_v2"): tensor_spec,
            ("torch", "FloatStorage"): (0, 4),
            ("torch", "LongStorage"): (27, 8),
        }[module, name]

    def persistent_load(self, descriptor):
        kind, dtype, key, device, size = descriptor
        if kind != "storage" or not key.isdecimal():
            raise ValueError("invalid checkpoint storage descriptor")
        return dtype, "model_weights/data/" + key, size


def convert(archive, output):
    if archive.resolve() == output.resolve():
        raise ValueError("checkpoint and output must be different files")
    with archive.open("rb") as source:
        if hashlib.file_digest(source, "sha256").hexdigest() != SHA256:
            raise ValueError(f"checkpoint SHA-256 mismatch (expected {SHA256})")
        source.seek(0)
        with tarfile.open(fileobj=source, mode="r:") as bundle:
            config = bundle.extractfile("./model_config.yaml").read().decode("utf-8")
            tokenizer = bundle.extractfile("./" + TOKENIZER).read()
            vocab = bundle.extractfile("./" + VOCAB).read().decode("utf-8").splitlines()
            tokens = [line.rsplit("\t", 1)[0] for line in vocab]
            if len(tokens) != 1024 or len(set(tokens)) != 1024 or tokens[0] != "<unk>":
                raise ValueError("unexpected SentencePiece vocabulary")
            with zipfile.ZipFile(bundle.extractfile("./model_weights.ckpt")) as checkpoint:
                write_gguf(checkpoint, output, config, tokenizer, tokens)


def write_gguf(checkpoint, output, config, tokenizer, tokens):
    if checkpoint.read("model_weights/byteorder") != b"little":
        raise ValueError("expected little-endian checkpoint")
    weights = CheckpointMetadata(io.BytesIO(checkpoint.read("model_weights/data.pkl"))).load()
    if len(weights) != 989:
        raise ValueError("unexpected checkpoint tensor count")

    meta = [
        ("general.architecture", 8, string(ARCH)),
        ("general.name", 8, string("Parakeet Unified EN 0.6B")),
        ("general.alignment", 4, struct.pack("<I", ALIGN)),
        ("general.source.url", 8, string(
            f"https://huggingface.co/nvidia/parakeet-unified-en-0.6b/tree/{REVISION}")),
        (ARCH + ".source.sha256", 8, string(SHA256)),
        (ARCH + ".converter.version", 4, struct.pack("<I", 1)),
        (ARCH + ".nemo.config", 8, string(config)),
        (ARCH + ".sentencepiece.model", 9, struct.pack("<IQ", 0, len(tokenizer)) + tokenizer),
        ("tokenizer.ggml.tokens", 9, struct.pack("<IQ", 8, len(tokens)) + b"".join(map(string, tokens))),
    ]
    header = b"GGUF" + struct.pack("<IQQ", 3, len(weights), len(meta))
    header += b"".join(string(key) + struct.pack("<I", kind) + value for key, kind, value in meta)
    offset = 0
    payloads = []
    for name, ((dtype, width), key, shape) in weights.items():
        size = width * math.prod(shape)
        if checkpoint.getinfo(key).file_size != size:
            raise ValueError(f"{name}: storage size mismatch")
        dims = tuple(reversed(shape)) or (1,)
        header += string(name) + struct.pack("<I", len(dims))
        header += struct.pack("<" + "Q" * len(dims) + "IQ", *dims, dtype, offset)
        payloads.append((key, size))
        offset += size + (-size % ALIGN)

    # Keep any existing output recoverable until all input ZIP members pass their CRC checks.
    with tempfile.NamedTemporaryFile(dir=output.parent, delete=False) as out:
        temporary = Path(out.name)
        try:
            out.write(header)
            out.write(b"\0" * (-len(header) % ALIGN))
            for key, size in payloads:
                with checkpoint.open(key) as data:
                    shutil.copyfileobj(data, out, length=1 << 20)
                out.write(b"\0" * (-size % ALIGN))
            out.close()
            temporary.replace(output)
        finally:
            temporary.unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    try:
        convert(args.checkpoint, args.output)
    except (OSError, ValueError, KeyError, tarfile.TarError, zipfile.BadZipFile, pickle.UnpicklingError) as error:
        parser.exit(1, f"conversion failed: {error}\n")


if __name__ == "__main__":
    main()
