#!/usr/bin/env python3
"""Convert a pinned Cohere Transcribe 2.0 checkpoint to experimental BF16 GGUF."""

import argparse
import hashlib
import math
import struct
import tempfile
from pathlib import Path

from safetensors_to_gguf import ALIGN, string, tensors, write_gguf

CONVERTER_VERSION = "1"
# Model name: (general.name, publisher, revision, model.safetensors SHA-256, config.json SHA-256).
MODELS = {
    "cohere-transcribe-2.0": (
        "Cohere Transcribe 2.0", "CohereLabs/cohere-transcribe-2.0", "e7a14c47621a0b2f905fe22e42f601ac0e218201",
        "fa297096a0ca09110b7d21c89a8987ed5e8bfbd377809221dd45f0da11319e30",
        "ef82fbeab78cb16d616784ca68a0b718c1fefde75bb22de1703fb7a9fa006a68"),
    "cohere-transcribe-2.0-nano": (
        "Cohere Transcribe 2.0 Nano", "CohereLabs/cohere-transcribe-2.0-nano", "d99838e261282b5198596c33d7a106ca66230ff0",
        "4b59b6cec716eb988ac7e2e519293d42c5ddd6c615f58914849508f6d2bedc14",
        "257e3681520efc671c34dc065cb04efdb93cb0688ace7654ea2662e5ee506d95"),
}
# The two checkpoints share every other sidecar.
SIDECARS = {
    "processor_config.json": ("cohere_asr_v2.processor", "c6b8badb39b4621af0348edf9c2fca088ff178d8b6e664933c5023ced493b773"),
    "generation_config.json": ("cohere_asr_v2.generation", "66f1c7bee7c16a0ec29b660a9c178693aa3aebc527b5b49491eae5485f947bf4"),
    "tokenizer.json": ("tokenizer.huggingface.json", "e1d0e811976d86979b8d4320d26b52c626b45588b1d9bb39846613bdb054fee5"),
    "tokenizer_config.json": ("cohere_asr_v2.tokenizer_config", "9acb489676f6933e83f121cb0974d1f055b283dca5b7bf7c99cc647c7942abc3"),
    "alignment_tokenizer/tokenizer.json": ("cohere_asr_v2.alignment_tokenizer", "f8cc0473d6eddf38289a2084c3a12bbf211911ff95819fe5f3ee43c113bb1587"),
    "alignment_tokenizer/tokenizer_config.json": ("cohere_asr_v2.alignment_tokenizer_config", "0c661b8af99274bf302673793b8e85ae90050d330a8be42cf121f61c64c75f68"),
}


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def convert(assets, output, model):
    title, publisher, revision, checkpoint_sha256, config_sha256 = MODELS[model]
    values = {
        "general.architecture": "cohere_asr_v2",
        "general.name": title,
        "general.source.url": f"https://huggingface.co/{publisher}/tree/{revision}",
        "cohere_asr_v2.converter_version": CONVERTER_VERSION,
        "cohere_asr_v2.source_sha256": checkpoint_sha256,
    }
    sidecars = {"config.json": ("cohere_asr_v2.config", config_sha256), **SIDECARS}
    for filename, (key, expected) in sidecars.items():
        data = (assets / filename).read_bytes()
        if hashlib.sha256(data).hexdigest() != expected:
            raise ValueError(f"{filename}: SHA-256 mismatch for {revision}")
        values[key] = data.decode("utf-8")

    source = assets / "model.safetensors"
    # The full source digest binds every tensor name, shape, dtype and byte range.
    if sha256(source) != checkpoint_sha256:
        raise ValueError(f"{source.name}: SHA-256 mismatch for {revision}")
    chosen = []
    for name, spec, shard, base in tensors(source):
        if spec["dtype"] == "I64" and name.endswith(".num_batches_tracked"):
            continue  # Batch norm uses running statistics at inference.
        dims = spec["shape"]
        begin, end = spec["data_offsets"]
        if spec["dtype"] != "BF16" or not 1 <= len(dims) <= 4 or end - begin != 2 * math.prod(dims):
            raise ValueError(f"{name}: incompatible BF16 tensor")
        chosen.append((name, spec, shard, base))

    metadata = [(key, 8, string(value)) for key, value in values.items()]
    metadata += [
        ("general.alignment", 4, struct.pack("<I", ALIGN)),
        ("cohere_asr_v2.residual_stream_scale", 4, struct.pack("<I", 64)),
    ]
    with tempfile.TemporaryDirectory(dir=output.parent) as staging:
        staged = Path(staging) / output.name
        write_gguf(staged, chosen, metadata)
        digest = sha256(staged)
        output.hardlink_to(staged)
    print(f"SHA-256 {digest}  {output}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("assets", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--model", choices=MODELS, default="cohere-transcribe-2.0")
    args = parser.parse_args()
    if args.output.suffix != ".gguf":
        parser.error("output must end in .gguf")
    try:
        convert(args.assets, args.output, args.model)
    except (OSError, ValueError) as error:
        parser.exit(1, f"{error}\n")


if __name__ == "__main__":
    main()
