#!/usr/bin/env python3
"""ctest driver for kyutai_aux_gguf_test on synthetic data (no model download).

  aux_gguf_ctest.py CONVERTER READER_TEST

Writes a deterministic auxiliary safetensors with the real schema, converts it with
--kyutai-aux, checks the reader against it, and checks that malformed files and a
flipped payload byte are rejected.
"""
import json
import struct
import subprocess
import sys
import tempfile
from pathlib import Path

converter, reader = sys.argv[1], sys.argv[2]


def run(*args, expect):
    proc = subprocess.run(args, capture_output=True, text=True)
    if proc.returncode != expect:
        sys.exit(f"{args[0]} exited {proc.returncode}, expected {expect}\n{proc.stdout}{proc.stderr}")
    return proc.stdout + proc.stderr


# scratch in the working directory: each file is 64 MiB and /tmp is often a small tmpfs
with tempfile.TemporaryDirectory(dir=".") as tmp:
    tmp = Path(tmp)
    names = ["lm.initial_tokens"] + [f"mimi.codebook.{i}" for i in range(32)]
    header, blobs, end = {}, [], 0
    for i, name in enumerate(names):
        if i == 0:
            blob, dtype, shape = struct.pack("<33q", *range(-1, 32)), "I64", [33]
        else:  # distinct floats per codebook so a swapped or shifted tensor fails
            row = struct.pack("<256f", *(i + k / 256 for k in range(256)))
            blob, dtype, shape = row * 2048, "F32", [2048, 256]
        header[name] = {"dtype": dtype, "shape": shape, "data_offsets": [end, end + len(blob)]}
        blobs.append(blob)
        end += len(blob)
    text = json.dumps(header).encode()
    text += b" " * (-len(text) % 8)
    src = tmp / "kyutai_aux.safetensors"
    src.write_bytes(struct.pack("<Q", len(text)) + text + b"".join(blobs))

    gguf = tmp / "kyutai_aux.gguf"
    run(sys.executable, converter, str(gguf), str(src), "--kyutai-aux", expect=0)
    data = gguf.read_bytes()

    bad = {}
    bad["truncated"] = data[:-1]
    bad["count"] = data[:8] + struct.pack("<Q", 32) + data[16:]
    name = b"mimi.codebook.9"
    at = data.index(struct.pack("<Q", len(name)) + name) + 8 + len(name)
    bad["name"] = data.replace(name, b"mimi.codebook.X", 1)
    bad["type"] = data[:at + 20] + struct.pack("<I", 1) + data[at + 24:]  # n_dims u32, 2 x u64 dims, then type
    bad["shape"] = data[:at + 4] + struct.pack("<Q", 128) + data[at + 12:]
    out = run(reader, str(src), str(gguf), expect=0)
    for label, payload in bad.items():  # one at a time to bound disk use
        path = tmp / f"bad-{label}.gguf"
        path.write_bytes(payload)
        message = run(reader, str(src), str(gguf), str(path), expect=0)
        if "invalid Kyutai auxiliary GGUF" not in message:
            sys.exit(f"{label}: malformed file was not rejected\n{message}")
        out += f"{label}: {message.splitlines()[0]}\n"
        path.unlink()

    # Preserve the payload and offsets while inserting a trailing singleton dimension.
    cursor = struct.calcsize("<4sIQQ") + len(b"general.alignment") + struct.calcsize("<QII")
    rank_fields = {}
    for name in names:
        cursor += struct.calcsize("<Q") + len(name)
        rank, = struct.unpack_from("<I", data, cursor)
        dims_end = cursor + struct.calcsize("<I") + rank * struct.calcsize("<Q")
        rank_fields[name] = (cursor, rank, dims_end)
        cursor = dims_end + struct.calcsize("<IQ")
    data_start = (cursor + 31) & ~31
    for name in ("lm.initial_tokens", "mimi.codebook.9"):
        field, rank, dims_end = rank_fields[name]
        header = data[:field] + struct.pack("<I", rank + 1) + data[field + 4:dims_end]
        header += struct.pack("<Q", 1) + data[dims_end:cursor]
        path = tmp / f"bad-rank-{name}.gguf"
        path.write_bytes(header + bytes(-len(header) % 32) + data[data_start:])
        message = run(reader, str(src), str(gguf), str(path), expect=0)
        if f"tensor rank for {name}" not in message:
            sys.exit(f"{name}: wrong rank was not rejected by schema validation\n{message}")
        out += message.splitlines()[0] + "\n"
        path.unlink()

    flipped = bytearray(data)
    flipped[-1] ^= 1
    gguf.write_bytes(flipped)
    if "tensor differs: mimi.codebook." not in run(reader, str(src), str(gguf), expect=1):
        sys.exit("flipped payload byte was not detected")
    print(out + "flipped payload byte detected")
