"""Check that the CLI rejects a Cohere pack with a missing or misshapen tensor before reading weights.

Run with the installed multimodal-cli, a local conversion of a pinned checkpoint, and a WAV file.
Each corrupt copy is sparse: only its header is written.
"""

import argparse
import os
import struct
import subprocess
import tempfile
import time
from pathlib import Path


def header(path):
    with path.open("rb") as stream:
        data = stream.read(64 << 20)
    assert data[:4] == b"GGUF"
    _, count, kv = struct.unpack_from("<IQQ", data, 4)
    pos = 24

    def string(pos):
        size, = struct.unpack_from("<Q", data, pos)
        return data[pos + 8:pos + 8 + size].decode(), pos + 8 + size

    for _ in range(kv):
        _, pos = string(pos)
        kind, = struct.unpack_from("<I", data, pos)
        pos += 4
        assert kind in (4, 8), kind
        pos = pos + 4 if kind == 4 else string(pos)[1]
    tensors = {}
    for _ in range(count):
        start = pos
        name, pos = string(pos)
        rank, = struct.unpack_from("<I", data, pos)
        tensors[name] = (start, pos + 4, struct.unpack_from(f"<{rank}Q", data, pos + 4))
        pos += 4 + 8 * rank + 12
    return bytearray(data[:pos]), tensors


def check(cli, pack, audio, directory, model):
    data, tensors = header(pack)
    size = pack.stat().st_size

    def run(edit, expected):
        corrupt = bytearray(data)
        edit(corrupt)
        path = directory / "corrupt.gguf"
        with path.open("wb") as stream:
            stream.write(corrupt)
        os.truncate(path, size)
        start = time.perf_counter()
        result = subprocess.run([cli, "--model", model, "--device-kind", "cpu",
                                 "--pack", path, "--audio", audio], capture_output=True, text=True, timeout=5)
        elapsed = time.perf_counter() - start
        assert result.returncode == 1 and not result.stdout and expected in result.stderr, result
        print(f"PASS {expected!r} in {elapsed:.2f} s: {result.stderr.strip()}")

    for name in ("encoder.layers.17.conv.depthwise_conv.weight",
                 "aux_ctc.boundary_head.out.weight", "preprocessor.featurizer.window"):
        start, _, _ = tensors[name]
        end = start + 8 + len(name)
        run(lambda b: b.__setitem__(slice(end - 1, end), b"X"), "missing Cohere tensor " + name)
    for name in ("encoder.layers.0.feed_forward1.up_proj.weight", "aux_ctc.boundary_head.sub"):
        _, dims, shape = tensors[name]
        assert len(shape) == 2 and shape[0] != shape[1], shape
        run(lambda b: struct.pack_into("<2Q", b, dims, shape[1], shape[0]), "invalid Cohere tensor shape " + name)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cli", type=Path)
    parser.add_argument("pack", type=Path)
    parser.add_argument("audio", type=Path)
    parser.add_argument("--model", choices=["cohere-transcribe-2.0", "cohere-transcribe-2.0-nano"],
                        default="cohere-transcribe-2.0")
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as directory:
        check(args.cli, args.pack, args.audio, Path(directory), args.model)
