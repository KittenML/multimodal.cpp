#!/usr/bin/env python3
"""Convert the pinned MyShell Korean acoustic checkpoint to a development GGUF."""
import argparse
from collections import OrderedDict
from hashlib import sha256
from math import prod
from pathlib import Path
import pickle
import shutil
import struct
import sys
import tempfile
from zipfile import ZipFile

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "tools"))
from safetensors_to_gguf import ALIGN, string

PUBLISHER = "myshell-ai/MeloTTS-Korean"
REVISION = "0207e5adfc90129a51b6b03d89be6d84360ed323"
CHECKPOINT_SHA256 = "48e3ff3fd0b5348e095f0468e60ae727507564100f58142ef3a922ead6e0a4d0"
CONFIG_SHA256 = "74543376976dfadde45ba34336fa79c7e95509f43a7c2e701b22c0f71fd7695c"


def tensor_view(storage, offset, shape, strides, _requires_grad, _hooks):
    if offset or not 1 <= len(shape) <= 4 or any(n <= 0 for n in shape):
        raise ValueError(f"{storage}: unsupported tensor view")
    # Singleton dimensions can carry any stride without affecting the layout.
    for i, size in enumerate(shape):
        if size > 1 and strides[i] != prod(shape[i + 1:]):
            raise ValueError(f"{storage}: tensor is not contiguous")
    path, elements = storage
    if prod(shape) != elements:
        raise ValueError(f"{path}: tensor does not consume its complete storage")
    return path, shape


class CheckpointReader(pickle.Unpickler):
    def find_class(self, module, name):
        allowed = {
            ("collections", "OrderedDict"): OrderedDict,
            ("torch", "FloatStorage"): "F32",
            ("torch._utils", "_rebuild_tensor_v2"): tensor_view,
        }
        try:
            return allowed[module, name]
        except KeyError:
            raise ValueError(f"unsupported checkpoint global {module}.{name}") from None

    def persistent_load(self, record):
        kind, dtype, key, device, elements = record
        if kind != "storage" or dtype != "F32" or device != "cpu" or not key.isdecimal():
            raise ValueError(f"unsupported checkpoint storage {record}")
        return f"checkpoint/data/{key}", elements


def convert(checkpoint, config, output):
    if output.suffix != ".gguf" or output.resolve() in (checkpoint.resolve(), config.resolve()):
        raise ValueError("use a separate .gguf output path")
    config_bytes = config.read_bytes()
    if sha256(config_bytes).hexdigest() != CONFIG_SHA256:
        raise ValueError("config SHA-256 does not match the pinned Korean config")
    with checkpoint.open("rb") as source:
        digest = sha256()
        for block in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(block)
        if digest.hexdigest() != CHECKPOINT_SHA256:
            raise ValueError("checkpoint SHA-256 does not match the pinned Korean checkpoint")
        source.seek(0)
        with ZipFile(source) as archive:
            if archive.read("checkpoint/byteorder") != b"little":
                raise ValueError("expected little-endian F32 storage")
            with archive.open("checkpoint/data.pkl") as metadata:
                state = CheckpointReader(metadata).load()["model"]
            write_gguf(archive, state, config_bytes.decode("utf-8"), output)


def write_gguf(archive, state, config, output):
    metadata = {
        "general.architecture": "melotts",
        "general.name": "MeloTTS Korean",
        "melotts.config_json": config,
        "melotts.source.repository": PUBLISHER,
        "melotts.source.revision": REVISION,
        "melotts.source.checkpoint_sha256": CHECKPOINT_SHA256,
        "melotts.source.config_sha256": CONFIG_SHA256,
    }
    # The posterior encoder consumes reference spectrograms during training.
    inference = {name: tensor for name, tensor in state.items() if not name.startswith("enc_q.")}
    header = bytearray(struct.pack("<4sIQQ", b"GGUF", 3, len(inference), len(metadata)))
    for key, value in metadata.items():
        header += string(key) + struct.pack("<I", 8) + string(value)

    offset = 0
    payloads = []
    for name, (path, shape) in inference.items():
        size = prod(shape) * 4
        if archive.getinfo(path).file_size != size:
            raise ValueError(f"{name}: storage size does not match shape")
        header += string(name) + struct.pack("<I", len(shape))
        header += struct.pack("<" + "Q" * len(shape), *reversed(shape))
        header += struct.pack("<IQ", 0, offset)  # GGML_TYPE_F32
        payloads.append((path, size))
        offset += size + (-size % ALIGN)

    with tempfile.NamedTemporaryFile(dir=output.parent, delete=False) as target:
        temp = Path(target.name)
        try:
            with target:
                target.write(header)
                target.write(bytes(-len(header) % ALIGN))
                for path, size in payloads:
                    with archive.open(path) as storage:
                        shutil.copyfileobj(storage, target)
                    target.write(bytes(-size % ALIGN))
            temp.replace(output)
        finally:
            temp.unlink(missing_ok=True)
    print(f"{len(inference)} F32 tensors, {offset} aligned tensor bytes")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("config", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    try:
        convert(args.checkpoint, args.config, args.output)
    except (OSError, ValueError) as error:
        parser.exit(1, f"{error}\n")


if __name__ == "__main__":
    main()
