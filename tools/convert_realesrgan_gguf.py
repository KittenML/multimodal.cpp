#!/usr/bin/env python3
"""Convert a Real-ESRGAN checkpoint (.pth, the publisher's or your own) to GGUF.

  convert_realesrgan_gguf.py WEIGHTS.pth OUT.gguf [--precision f32|f16] [--name NAME]

The network (RRDBNet or SRVGGNetCompact), its scale and its size are read from the tensors. `params_ema` is preferred
over `params`, as the publisher's script does. No dependencies: the checkpoint is read with a restricted unpickler that
builds nothing but tensors, so loading a file runs no code from it.
"""
import argparse
import array
import collections
import hashlib
import io
import pickle
import struct
import sys
import zipfile
from pathlib import Path

ALIGN = 32
PRECISIONS = {"f32": 0, "f16": 1}
STORAGE = {"FloatStorage": "f", "HalfStorage": "e", "DoubleStorage": "d"}


class Storage:
    def __init__(self, kind, data):
        self.kind, self.data = kind, data


def rebuild(storage, offset, size, stride, *_):
    count = 1
    for side in size:
        count *= side
    expected = 1
    for side, step in zip(reversed(size), reversed(stride)):
        if side != 1 and step != expected:
            raise pickle.UnpicklingError("only contiguous tensors are supported")
        expected *= side
    width = struct.calcsize("<" + storage.kind)
    raw = storage.data[offset * width:(offset + count) * width]
    if len(raw) != count * width:
        raise pickle.UnpicklingError("a tensor reaches past its storage")
    return tuple(size), list(struct.unpack(f"<{count}{storage.kind}", raw))


class Tensors(pickle.Unpickler):
    def __init__(self, data, archive, root):
        super().__init__(io.BytesIO(data))
        self.archive, self.root = archive, root

    def find_class(self, module, name):
        if module == "collections" and name == "OrderedDict":
            return collections.OrderedDict
        if module == "torch._utils" and name == "_rebuild_tensor_v2":
            return rebuild
        if module == "torch" and name in STORAGE:
            return STORAGE[name]
        raise pickle.UnpicklingError(f"refusing to load {module}.{name}")

    def persistent_load(self, pid):
        kind, storage, key, _device, _count = pid
        if kind != "storage":
            raise pickle.UnpicklingError(f"unknown persistent id {kind}")
        return Storage(storage, self.archive.read(f"{self.root}/data/{key}"))


def load(path):
    with zipfile.ZipFile(path) as archive:
        pickles = [name for name in archive.namelist() if name.endswith("/data.pkl")]
        if len(pickles) != 1:
            raise SystemExit(f"{path}: not a PyTorch checkpoint")
        loaded = Tensors(archive.read(pickles[0]), archive, pickles[0].rsplit("/", 1)[0]).load()
    for key in ("params_ema", "params"):
        if key in loaded:
            return loaded[key]
    return loaded


def describe(state):
    """The network's metadata from the names and shapes of its tensors."""
    if "conv_first.weight" in state:
        inputs = state["conv_first.weight"][0][1]
        if inputs not in (3, 12) or state["conv_first.weight"][0][0] != 64 or state["body.0.rdb1.conv1.weight"][0][0] != 32:
            raise SystemExit("unsupported RRDBNet: expected 64 features, 32 grow channels and scale 2 or 4")
        blocks = 0
        while f"body.{blocks}.rdb1.conv1.weight" in state:
            blocks += 1
        expected = 2 * (blocks * 15 + 6)
        if len(state) != expected:
            raise SystemExit(f"unsupported RRDBNet: {len(state)} tensors, expected {expected}")
        return "rrdbnet", 2 if inputs == 12 else 4, blocks
    if "body.0.weight" in state and state["body.0.weight"][0][:2] == (64, 3):
        last = max(int(name.split(".")[1]) for name in state)
        convs = last // 2 - 1
        if state[f"body.{last}.weight"][0][0] != 48 or len(state) != 3 * (convs + 1) + 2:
            raise SystemExit("unsupported SRVGGNetCompact: expected 64 features, PReLU and scale 4")
        return "srvgg", 4, convs
    raise SystemExit("unknown network: expected a Real-ESRGAN RRDBNet or SRVGGNetCompact checkpoint")


def string(value):
    data = value.encode()
    return struct.pack("<Q", len(data)) + data


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("weights", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--precision", choices=PRECISIONS, default="f32")
    parser.add_argument("--name", help="the model's name in the GGUF metadata (default: the file's)")
    args = parser.parse_args()
    state = load(args.weights)
    network, scale, size = describe(state)

    tensors = []
    for name, (shape, values) in state.items():
        # weights of convolutions follow --precision; biases and PReLU slopes stay F32
        kind = args.precision if len(shape) == 4 else "f32"
        if kind == "f16":
            data = struct.pack(f"<{len(values)}e", *[max(-65504.0, min(65504.0, v)) for v in values])
        else:
            data = array.array("f", values)
            if sys.byteorder != "little":
                data.byteswap()
            data = data.tobytes()
        tensors.append((name, list(reversed(shape)), PRECISIONS[kind], data))

    metadata = [
        ("general.alignment", 4, struct.pack("<I", ALIGN)),
        ("general.architecture", 8, string("realesrgan")),
        ("general.name", 8, string(args.name or args.weights.stem)),
        ("general.license", 8, string("bsd-3-clause")),
        ("general.source.url", 8, string("https://github.com/xinntao/Real-ESRGAN")),
        ("general.source.sha256", 8, string(hashlib.sha256(args.weights.read_bytes()).hexdigest())),
        ("realesrgan.network", 8, string(network)),
        ("realesrgan.scale", 4, struct.pack("<I", scale)),
        ("realesrgan.blocks" if network == "rrdbnet" else "realesrgan.convs", 4, struct.pack("<I", size)),
    ]
    info, offset = b"", 0
    for name, ne, kind, data in tensors:
        info += string(name) + struct.pack("<I", len(ne)) + b"".join(struct.pack("<Q", n) for n in ne)
        info += struct.pack("<IQ", kind, offset)
        offset += len(data) + (-len(data)) % ALIGN
    head = b"GGUF" + struct.pack("<IQQ", 3, len(tensors), len(metadata))
    head += b"".join(string(k) + struct.pack("<I", t) + v for k, t, v in metadata) + info
    part = args.out.with_suffix(".part")
    with part.open("wb") as out:
        out.write(head + b"\0" * (-len(head) % ALIGN))
        for *_, data in tensors:
            out.write(data + b"\0" * (-len(data) % ALIGN))
    part.replace(args.out)
    print(f"{args.out}: {network}, {scale}x, {len(tensors)} tensors, {offset} bytes")


if __name__ == "__main__":
    main()
