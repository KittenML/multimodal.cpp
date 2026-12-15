#!/usr/bin/env python3
"""Convert the pinned Qwen3 ForcedAligner snapshot to an experimental BF16 GGUF."""

import argparse
import hashlib
import math
from pathlib import Path

from safetensors_to_gguf import string, tensors, write_gguf

PUBLISHER = "https://huggingface.co/Qwen/Qwen3-ForcedAligner-0.6B"
REVISION = "c7cbfc2048c462b0d63a45797104fc9db3ad62b7"
INPUTS = {
    "model.safetensors": "47831d0e82f96b20e9034dba01a075ee06436654719f6a68289e49f1b65ce0e7",
    "config.json": "d616c65d46c4b90bdc651b0a0963ea932732241140f337f9bb6b0335a9c8ef09",
    "preprocessor_config.json": "45e120a4eda2c20c5d7f2ea9354e63536bf35e27aa573fb7cdf78017b378770d",
    "tokenizer_config.json": "3ab80063f8511deb9566e6ad438d17b7a6277fcffd52d92854112f19d36bd81c",
    "vocab.json": "ca10d7e9fb3ed18575dd1e277a2579c16d108e32f27439684afa0e10b1440910",
    "merges.txt": "8831e4f1a044471340f7c0a83d7bd71306a5b867e95fd870f74d0c5308a904d5",
}


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(4 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def convert(snapshot, output):
    if output.suffix != ".gguf" or output.exists():
        raise ValueError("output must be a new .gguf file")

    for name, expected in INPUTS.items():
        if sha256(snapshot / name) != expected:
            raise ValueError(f"{name}: SHA-256 mismatch for Qwen revision {REVISION}")

    source = snapshot / "model.safetensors"
    chosen = sorted(tensors(source), key=lambda entry: entry[1]["data_offsets"][0])
    shapes = {name: spec["shape"] for name, spec, _, _ in chosen}
    if (len(shapes) != 708
            or shapes.get("thinker.lm_head.weight") != [5000, 1024]
            or shapes.get("thinker.model.embed_tokens.weight") != [152064, 1024]):
        raise ValueError("unexpected ForcedAligner tensor inventory")

    offset = 0
    for name, spec, _, base in chosen:
        begin, end = spec["data_offsets"]
        shape = spec["shape"]
        if (spec["dtype"] != "BF16" or not 1 <= len(shape) <= 4 or min(shape) <= 0
                or begin != offset or end - begin != 2 * math.prod(shape)):
            raise ValueError(f"{name}: invalid tensor type, dimensions or offsets")
        offset = end
    if base + offset != source.stat().st_size:
        raise ValueError("tensor byte counts do not match checkpoint size")

    metadata = {
        "general.architecture": "qwen3_forced_aligner",
        "general.name": "Qwen3 ForcedAligner 0.6B",
        "general.license": "apache-2.0",
        "general.source.url": PUBLISHER,
        "qwen3_forced_aligner.source.revision": REVISION,
        "qwen3_forced_aligner.source.weights_sha256": INPUTS["model.safetensors"],
    }
    for name in INPUTS:
        if name != "model.safetensors":
            metadata[f"qwen3_forced_aligner.source.{name}"] = (
                snapshot / name).read_bytes().decode("utf-8")
    write_gguf(output, chosen, [(key, 8, string(value)) for key, value in metadata.items()])
    print(f"SHA-256 {sha256(output)}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("snapshot", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    try:
        convert(args.snapshot, args.output)
    except (OSError, ValueError) as error:
        parser.exit(1, f"{parser.prog}: {error}\n")


if __name__ == "__main__":
    main()
