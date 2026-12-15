#!/usr/bin/env python3
"""Compare the Base checkpoint depth input adapter with the shared-ggml CPU probe.

Build ggml at 4b326040f9303c302abf1ab9703261be2286b167, then from the repository root:

  c++ -std=c++17 -O2 -I"$GGML_SOURCE/include" tests/mrt3_projection.cc \
    -L"$GGML_BUILD/src" -Wl,-rpath,"$GGML_BUILD/src" -lggml-cpu -lggml-base \
    -o mm_mrt3_projection
  python3 tests/reproduce_mrt3_projection.py mrt3_base.safetensors ./mm_mrt3_projection

Use checkpoints/mrt3_base.safetensors from google/magenta-realtime-3 at
d432ee581d834114ee99e1b11cca1b1d91f5b61b. The probe expects little-endian Linux CPU.
"""
import argparse
import hashlib
import json
import math
from pathlib import Path
import struct
import subprocess
import sys
import tempfile
import time

NAME = "params/depthformer/decoder/depth_body/depth_input_adapter/kernel"
GGUF_NAME = "mrt3.depth_input_adapter.weight"
TENSOR_SHA256 = "ebba45bfab0b1f946ecea563216fc1255d15491fa6affa9a4dfa0e539570837b"
INPUT_WIDTH = 3072
OUTPUT_WIDTH = 1024
TOOL = Path(__file__).resolve().parents[1] / "tools" / "safetensors_to_gguf.py"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("probe", type=Path)
    args = parser.parse_args()
    with args.checkpoint.open("rb") as source:
        header_size, = struct.unpack("<Q", source.read(8))
        if header_size > 1 << 20:
            parser.error("unexpected checkpoint header size")
        tensor = json.loads(source.read(header_size))[NAME]
        if tensor["shape"] != [INPUT_WIDTH, OUTPUT_WIDTH] or tensor["dtype"] != "F32":
            parser.error("expected the Base F32 depth input adapter")
        start, end = tensor["data_offsets"]
        size = INPUT_WIDTH * OUTPUT_WIDTH * 4
        if end - start != size:
            parser.error("invalid adapter offsets")
        source.seek(8 + header_size + start)
        payload = source.read(size)
        if len(payload) != size:
            parser.error("truncated depth input adapter")

    digest = hashlib.sha256(payload).hexdigest()
    if digest != TENSOR_SHA256:
        parser.error("depth input adapter differs from the pinned Base checkpoint")

    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory)
        mapping = root / "names.json"
        mapping.write_text(json.dumps({NAME: GGUF_NAME}), encoding="utf-8")
        gguf = root / "projection.gguf"
        subprocess.run([sys.executable, TOOL, gguf, args.checkpoint, "--prefix", NAME,
                        "--tensor-name-map", mapping], check=True, timeout=30)

        started = time.perf_counter()
        values = subprocess.check_output([args.probe.resolve(), gguf], text=True, timeout=30)
        elapsed = time.perf_counter() - started
        actual = [float(value) for value in values.splitlines()]
        weights = struct.unpack(f"<{INPUT_WIDTH * OUTPUT_WIDTH}f", payload)
        inputs = [(i % 31 - 15) / 32 for i in range(INPUT_WIDTH)]
        expected = [math.fsum(value * weights[row * OUTPUT_WIDTH + column]
                              for row, value in enumerate(inputs))
                    for column in range(OUTPUT_WIDTH)]
        print(json.dumps({
            "tensor_sha256": digest,
            "gguf_sha256": hashlib.sha256(gguf.read_bytes()).hexdigest(),
            "cpu_probe_process_seconds": elapsed,
            "outputs": len(actual),
            "max_abs_error": max((abs(a - b) for a, b in zip(actual, expected)), default=None),
        }))
        if len(actual) != OUTPUT_WIDTH or not all(
                math.isclose(a, b, rel_tol=1e-5, abs_tol=1e-5) for a, b in zip(actual, expected)):
            sys.exit("depth input adapter disagrees with the input-major reference")

        with gguf.open("r+b") as output:
            output.truncate(gguf.stat().st_size - 1)
        rejected = subprocess.run([args.probe.resolve(), gguf], capture_output=True, text=True, timeout=30)
        if rejected.returncode != 1 or "cannot read depth input adapter" not in rejected.stderr:
            sys.exit("CPU probe failed to reject the truncated GGUF payload")


if __name__ == "__main__":
    main()
