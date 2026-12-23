#!/usr/bin/env python3
"""Convert the pinned WeSpeaker VoxCeleb ResNet34-LM checkpoint to GGUF (needs torch, safetensors).

  convert_wespeaker_gguf.py avg_model OUT.gguf [--type f32|f16|bf16]

f32 keeps the publisher's tensors bit for bit; f16 and bf16 round the convolution and head weights.

avg_model is the publisher's file at the pinned revision. The classification head used only in training
(projection.weight) and the batch counters are left out.
"""
import argparse
import hashlib
import struct
import tempfile
from pathlib import Path

from safetensors_to_gguf import ALIGN, string, tensors, write_gguf

CONVERTER_VERSION = "1"
PUBLISHER = "Wespeaker/wespeaker-voxceleb-resnet34-LM"
REVISION = "f0c48c298fd835726c27956a5d617bad7115627e"
CHECKPOINT_SHA256 = "9872b375f2c6a3851ca471cbbf59e06efd23a627d78bf5872e1f0269fd298449"
BLOCKS = [3, 4, 6, 3]


def expected():
    """Name -> shape of every tensor the runtime reads."""
    def conv_bn(conv, bn, out, inp, k):
        rows = {f"{conv}.weight": [out, inp, k, k]}
        rows.update({f"{bn}.{leaf}": [out] for leaf in ("weight", "bias", "running_mean", "running_var")})
        return rows

    rows = conv_bn("conv1", "bn1", 32, 1, 3)
    inp = 32
    for stage, blocks in enumerate(BLOCKS):
        out = 32 << stage
        for i in range(blocks):
            p = f"layer{stage + 1}.{i}."
            rows.update(conv_bn(p + "conv1", p + "bn1", out, inp, 3))
            rows.update(conv_bn(p + "conv2", p + "bn2", out, out, 3))
            if inp != out:
                rows.update(conv_bn(p + "shortcut.0", p + "shortcut.1", out, inp, 1))
            inp = out
    rows.update({"seg_1.weight": [256, 5120], "seg_1.bias": [256]})
    return rows


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def convert(source, output, kind="f32"):
    import torch
    from safetensors.torch import save_file

    checkpoint = sha256(source)
    if checkpoint != CHECKPOINT_SHA256:
        raise ValueError(f"{source}: SHA-256 mismatch for {PUBLISHER} {REVISION}")
    state = torch.load(source, map_location="cpu", weights_only=True)
    want = expected()
    for name, shape in want.items():
        got = state.get(name)
        if got is None or got.dtype != torch.float32 or list(got.shape) != shape:
            raise ValueError(f"{name}: expected a float32 tensor of shape {shape}")
    extra = [n for n in state if n not in want and not n.endswith("num_batches_tracked") and n != "projection.weight"]
    if extra:
        raise ValueError(f"unknown tensors: {extra[:5]}")

    def text(key, value):
        return (key, 8, string(value))

    def number(key, value):
        return (key, 4, struct.pack("<I", value))  # 4: uint32

    metadata = [
        ("general.alignment", 4, struct.pack("<I", ALIGN)),
        text("general.architecture", "wespeaker_resnet"),
        text("general.name", "WeSpeaker VoxCeleb ResNet34-LM"),
        text("general.license", "cc-by-4.0"),
        text("general.source.url", f"https://huggingface.co/{PUBLISHER}/tree/{REVISION}"),
        text("wespeaker.converter_version", CONVERTER_VERSION),
        text("wespeaker.source_sha256", checkpoint),
        number("wespeaker.sample_rate", 16000),
        number("wespeaker.mel_bins", 80),
        number("wespeaker.embedding_dim", 256),
    ]
    with tempfile.TemporaryDirectory() as tmp:
        staged = Path(tmp) / "model.safetensors"
        dtype = {"f32": torch.float32, "f16": torch.float16, "bf16": torch.bfloat16}[kind]
        # convolution and head weights have 4 and 2 dimensions; the batch normalisation the loader folds stays F32
        save_file({name: (state[name].to(dtype) if state[name].dim() > 1 else state[name]).contiguous() for name in want},
                  staged)
        write_gguf(output, sorted(tensors(staged), key=lambda t: t[0]), metadata)
    print(f"SHA-256 {sha256(output)}  {output}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--type", choices=("f32", "f16", "bf16"), default="f32")
    args = parser.parse_args()
    try:
        convert(args.checkpoint, args.output, args.type)
    except (OSError, ValueError) as error:
        parser.exit(1, f"{error}\n")


if __name__ == "__main__":
    main()
