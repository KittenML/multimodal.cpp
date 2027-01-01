#!/usr/bin/env python3
"""Convert the publisher's ACE-Step 1.5 (turbo) checkpoint into one GGUF file per component.

    python3 tools/convert_ace_step_gguf.py MODEL_DIR OUT_DIR [--dtype bf16|f32|f16] [--only NAME]

MODEL_DIR holds acestep-v15-turbo/, acestep-5Hz-lm-1.7B/, Qwen3-Embedding-0.6B/ and vae/. --dtype sets the matrices
(default bf16, the publisher's dtype). Vectors (norm scales, biases) and the small tables are stored as F32. Quantize
further with vc-gguf-quantize from the BF16 files:

    vc-gguf-quantize OUT_DIR/ace-step-1.5-turbo-bf16.gguf OUT_DIR/ace-step-1.5-turbo-q8_0.gguf q8_0

Layout changes, so that the engine only needs matrix products:
  - the DiT's two patch convolutions become matrices over two frames; the audio tokenizer's encoder side is left
    out (only modes that start from audio need it);
  - the VAE's weight-normalised convolutions are folded and stored per kernel position, [kernel * out, in]; only
    its decoder is kept;
  - Snake's alpha and beta are stored as exp(alpha) and 1 / exp(beta).
Needs numpy, and torch for the silence latent's .pt file.
"""
import argparse
import json
import struct
from pathlib import Path

import numpy as np

REVISION = "19671f406d603126926c1b7e2adc169acbcade22"
NAMES = {
    "ace-step-1.5-turbo": "acestep-v15-turbo",
    "ace-step-1.5-lm": "acestep-5Hz-lm-1.7B",
    "ace-step-1.5-text-encoder": "Qwen3-Embedding-0.6B",
    "ace-step-1.5-vae": "vae",
}
GGML_TYPES = {"F32": 0, "F16": 1, "BF16": 30}
ALIGNMENT = 32


def text(value):
    data = value.encode()
    return struct.pack("<Q", len(data)) + data


def read_safetensors(path):
    """{name: (dtype, shape, absolute offset, byte count)}"""
    with path.open("rb") as file:
        length = struct.unpack("<Q", file.read(8))[0]
        header = json.loads(file.read(length))
    result = {}
    for name, spec in header.items():
        if name != "__metadata__":
            start, end = spec["data_offsets"]
            result[name] = (spec["dtype"], spec["shape"], 8 + length + start, end - start)
    return result


def to_f32(raw, dtype):
    if dtype == "BF16":
        return (np.frombuffer(raw, "<u2").astype("<u4") << 16).view("<f4")
    return np.frombuffer(raw, {"F32": "<f4", "F16": "<f2"}[dtype]).astype("<f4")


def from_f32(values, dtype):
    values = np.ascontiguousarray(values, "<f4")
    if dtype == "BF16":  # round to nearest, ties to even
        bits = values.view("<u4").astype("<u8")
        return ((bits + 0x7FFF + ((bits >> 16) & 1)) >> 16).astype("<u2")
    return values.astype({"F32": "<f4", "F16": "<f2"}[dtype])


class Source:
    def __init__(self, path):
        self.path, self.index = path, read_safetensors(path)

    def __call__(self, name):
        dtype, shape, start, count = self.index[name]
        with self.path.open("rb") as file:
            file.seek(start)
            raw = file.read(count)
        if len(raw) != count:
            raise ValueError(f"{self.path} ended early")
        return to_f32(raw, dtype).reshape(shape)


def weight_norm(source, name):
    g, v = source(name + ".weight_g"), source(name + ".weight_v")
    return g * v / np.linalg.norm(v.reshape(len(v), -1), axis=1).reshape(g.shape)


def dit_tensors(folder):
    """Yields (name, array). Matrices keep the publisher's names."""
    source = Source(folder / "model.safetensors")
    for name in sorted(source.index):
        # The audio tokenizer's encoder side serves modes that start from audio, which this port does not have.
        if (name.startswith("tokenizer.") and not name.startswith("tokenizer.quantizer.project_out.")) or name in (
                "null_condition_emb", "encoder.timbre_encoder.special_token"):
            continue
        value = source(name)
        if name == "decoder.proj_in.1.weight":  # [width, 192, 2]: one row over frame 0's channels, then frame 1's
            yield "decoder.proj_in.weight", value.transpose(0, 2, 1).reshape(value.shape[0], -1)
        elif name == "decoder.proj_in.1.bias":
            yield "decoder.proj_in.bias", value
        elif name == "decoder.proj_out.1.weight":  # [width, 64, 2]: the 64 channels of frame 0, then of frame 1
            yield "decoder.proj_out.weight", value.transpose(2, 1, 0).reshape(-1, value.shape[0])
        elif name == "decoder.proj_out.1.bias":
            yield "decoder.proj_out.bias", np.concatenate([value, value])
        elif name.endswith(("scale_shift_table", "special_tokens")):
            yield name, value.reshape(-1, value.shape[-1])
        else:
            yield name, value
    import torch  # only this file is a pickle

    silence = torch.load(folder / "silence_latent.pt", map_location="cpu", weights_only=True)
    if silence.dim() != 3 or silence.shape[1] != 64:
        raise ValueError(f"silence latent is {tuple(silence.shape)}, not [1, 64, frames]")
    yield "silence_latent", silence[0].transpose(0, 1).float().numpy()


def vae_tensors(folder):
    source = Source(folder / "diffusion_pytorch_model.safetensors")
    names = sorted(name for name in source.index if name.startswith("decoder."))
    for name in names:
        if name.endswith(".weight_g"):
            continue
        if name.endswith(".weight_v"):
            stem = name.removesuffix(".weight_v")
            weight = weight_norm(source, stem)
            # Conv1d is [out, in, kernel]; ConvTranspose1d (conv_t1) is [in, out, kernel]. Both become one matrix
            # [kernel * out, in]: the rows of kernel position 0, then of position 1, and so on.
            order = (2, 1, 0) if stem.endswith("conv_t1") else (2, 0, 1)
            weight = weight.transpose(order)
            yield stem + ".weight", weight.reshape(-1, weight.shape[-1])
        elif name.endswith(".alpha"):
            yield name, np.exp(source(name)).reshape(-1)
        elif name.endswith(".beta"):
            yield name, (1.0 / np.exp(source(name))).reshape(-1)
        else:
            yield name, source(name)


def plain_tensors(folder):
    source = Source(folder / "model.safetensors")
    for name in sorted(source.index):
        yield name, source(name)


def stored_type(name, value, dtype):
    small = ("scale_shift_table", "special_tokens", "silence_latent", "alpha", "beta")
    return "F32" if value.ndim < 2 or name.endswith(small) else dtype


def convert(folder, destination, component, dtype):
    tensors = {"acestep-v15-turbo": dit_tensors, "vae": vae_tensors}.get(component, plain_tensors)
    metadata = [("general.architecture", "ace-step"), ("ace_step.component", component), ("general.source.revision", REVISION)]
    if (folder / "tokenizer.json").exists():
        metadata.append(("tokenizer.huggingface.json", (folder / "tokenizer.json").read_text()))
    body = destination.with_name(destination.name + ".body")
    infos, offset = [], 0
    with body.open("wb") as out:  # the header needs every shape first
        for name, value in tensors(folder):
            name = name.removeprefix("model.")
            if len(name) >= 64:  # GGML_MAX_NAME
                raise ValueError(f"tensor name too long for GGUF readers: {name}")
            target = stored_type(name, value, dtype)
            data = from_f32(value, target).tobytes()
            infos.append((name, list(reversed(value.shape)), target, offset))
            out.write(data)
            out.write(bytes(-len(data) % ALIGNMENT))
            offset += -(-len(data) // ALIGNMENT) * ALIGNMENT
    header = bytearray(b"GGUF" + struct.pack("<IQQ", 3, len(infos), len(metadata)))
    for key, value in metadata:
        header += text(key) + struct.pack("<I", 8) + text(value)
    for name, extents, target, at in infos:
        header += text(name) + struct.pack("<I", len(extents)) + struct.pack(f"<{len(extents)}Q", *extents)
        header += struct.pack("<IQ", GGML_TYPES[target], at)
    header += bytes(-len(header) % ALIGNMENT)
    partial = destination.with_name(destination.name + ".partial")
    with partial.open("wb") as out, body.open("rb") as data:
        out.write(header)
        while piece := data.read(1 << 24):
            out.write(piece)
    body.unlink()
    partial.rename(destination)
    return len(infos)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("model", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--dtype", choices=("bf16", "f32", "f16"), default="bf16")
    parser.add_argument("--only", choices=tuple(NAMES), action="append")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    for name, component in NAMES.items():
        if args.only and name not in args.only:
            continue
        if args.dtype == "f16" and name.endswith("-lm"):
            print(f"{name}: kept BF16, its activations reach 9e5 and FP16 ends at 65504")
            continue
        destination = args.out / f"{name}-{args.dtype}.gguf"
        count = convert(args.model / component, destination, component, args.dtype.upper())
        print(destination, count, destination.stat().st_size)
