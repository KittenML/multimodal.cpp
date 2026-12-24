#!/usr/bin/env python3
"""Convert the pinned MIT AST AudioSet checkpoint to GGUF.

  convert_ast_gguf.py ASSETS OUT.gguf [--precision f32|f16|bf16|q8_0|q4_0|q4_k] [--ggml libggml-base.so]
ASSETS holds config.json, preprocessor_config.json and model.safetensors.

f32 copies every tensor bit for bit and needs no dependencies; the others need numpy. They store the matrices in that
type (q packs keep the patch projection in F16); norms, biases and the class, distillation and position tables stay
F32. q4_0 and q4_k are quantised by ggml's own routine, from the library --ggml names.
"""
import argparse
import ctypes
import hashlib
import json
import math
import struct
from pathlib import Path

from convert_nemotron_asr_gguf import encode, retype
from safetensors_to_gguf import ALIGN, TYPES, string, tensors, write_gguf

CONVERTER_VERSION = "1"
PRECISIONS = ("f32", "f16", "bf16", "q8_0", "q4_0", "q4_k")
GGML_TYPES = {**TYPES, "F16": 1, "Q4_0": 2, "Q8_0": 8, "Q4_K": 12}
PUBLISHER = "MIT/ast-finetuned-audioset-10-10-0.4593"
REVISION = "f826b80d28226b62986cc218e5cec390b1096902"
CHECKPOINT_SHA256 = "ae0c1e2ad4e1381d851fa9bf298ba13ebc9c5a914cdee2dbe427a6583869924d"
ROOT = "audio_spectrogram_transformer."
LAYER = {
    "layernorm_before": "attn_norm", "attention.attention.query": "attn_q", "attention.attention.key": "attn_k",
    "attention.attention.value": "attn_v", "attention.output.dense": "attn_o", "layernorm_after": "ffn_norm",
    "intermediate.dense": "ffn_up", "output.dense": "ffn_down",
}
OTHER = {
    ROOT + "embeddings.patch_embeddings.projection": "patch", ROOT + "layernorm": "norm",
    "classifier.layernorm": "head_norm", "classifier.dense": "head",
}
TOKENS = {"embeddings.cls_token": "cls_token", "embeddings.distillation_token": "dist_token",
          "embeddings.position_embeddings": "pos_embed"}


def rename(name):
    """Publisher tensor name -> pack name (ggml limits names to 63 bytes), or None if unknown."""
    if name.startswith(ROOT) and name[len(ROOT):] in TOKENS:
        return TOKENS[name[len(ROOT):]]
    base, _, leaf = name.rpartition(".")
    if base in OTHER:
        return f"{OTHER[base]}.{leaf}"
    prefix = ROOT + "encoder.layer."
    if base.startswith(prefix):
        index, _, part = base[len(prefix):].partition(".")
        if part in LAYER:
            return f"blk.{index}.{LAYER[part]}.{leaf}"
    return None


def stored_type(name, shape, precision):
    """The GGUF type of one tensor, by its name in the pack, in a pack of the given precision."""
    if precision == "f32" or len(shape) != 2 or not name.endswith(".weight"):
        return "F32"
    # The patch projection is a convolution at the publisher: the quantised packs keep it in F16, as audio.cpp does.
    return "F16" if name == "patch.weight" and precision.startswith("q") else precision.upper()


def ggml_encoder(library):
    """encode() for the block types that ggml quantises itself."""
    import numpy as np
    ggml = ctypes.CDLL(library)
    ggml.ggml_row_size.restype = ggml.ggml_quantize_chunk.restype = ctypes.c_size_t
    ggml.ggml_row_size.argtypes = [ctypes.c_int, ctypes.c_int64]
    ggml.ggml_quantize_chunk.argtypes = [ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int64,
                                         ctypes.c_int64, ctypes.c_int64, ctypes.c_void_p]

    def quantise(values, dtype, row):
        values = np.ascontiguousarray(values, np.float32)
        code, rows = GGML_TYPES[dtype], values.size // row
        out = ctypes.create_string_buffer(ggml.ggml_row_size(code, row) * rows)
        written = ggml.ggml_quantize_chunk(code, values.ctypes.data, out, 0, rows, row, None)
        if written != len(out):
            raise ValueError(f"ggml wrote {written} of {len(out)} {dtype} bytes")
        return out.raw

    return quantise


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def convert(assets, output, precision="f32", ggml=None):
    config = json.loads((assets / "config.json").read_text())
    processor = json.loads((assets / "preprocessor_config.json").read_text())
    expected = dict(hidden_size=768, num_hidden_layers=12, num_attention_heads=12, intermediate_size=3072,
                    patch_size=16, frequency_stride=10, time_stride=10, max_length=1024, num_mel_bins=128)
    for key, value in expected.items():
        if config[key] != value:
            raise ValueError(f"config.json: {key} is {config[key]}, this runner supports {value}")
    labels = [config["id2label"][str(i)] for i in range(len(config["id2label"]))]
    if len(labels) != 527:
        raise ValueError(f"config.json: {len(labels)} labels, expected 527")

    source = assets / "model.safetensors"
    checkpoint = sha256(source)
    if checkpoint != CHECKPOINT_SHA256:
        raise ValueError(f"model.safetensors: SHA-256 mismatch for {REVISION}")
    chosen = []
    for name, spec, shard, base in tensors(source):
        target = rename(name)
        if target is None:
            raise ValueError(f"{name}: unknown tensor")
        shape = spec["shape"]
        if target == "patch.weight":
            shape = [shape[0], math.prod(shape[1:])]  # [768, 1, 16, 16] -> [768, 256], same bytes
        elif target in ("cls_token", "dist_token", "pos_embed"):
            shape = shape[1:]  # drop the leading batch axis of 1
        begin, end = spec["data_offsets"]
        if spec["dtype"] != "F32" or end - begin != 4 * math.prod(shape):
            raise ValueError(f"{name}: expected a dense F32 tensor")
        chosen.append((target, {**spec, "shape": shape}, shard, base))
    if len(chosen) != 12 * 16 + 11:
        raise ValueError(f"{len(chosen)} tensors, expected {12 * 16 + 11}")

    def text(key, value):
        return (key, 8, string(value))

    def number(key, value):
        return (key, 6, struct.pack("<f", value))  # 6: float32

    metadata = [
        ("general.alignment", 4, struct.pack("<I", ALIGN)),
        text("general.architecture", "ast_audioset"),
        text("general.name", "AST AudioSet 10-10-0.4593"),
        text("general.license", "bsd-3-clause"),
        text("general.source.url", f"https://huggingface.co/{PUBLISHER}/tree/{REVISION}"),
        text("ast_audioset.converter_version", CONVERTER_VERSION),
        text("ast_audioset.source_sha256", checkpoint),
        number("ast_audioset.feature_mean", processor["mean"]),
        number("ast_audioset.feature_std", processor["std"]),
        ("ast_audioset.labels", 9, struct.pack("<IQ", 8, len(labels)) + b"".join(string(s) for s in labels)),
    ]
    if precision == "f32":
        write_gguf(output, chosen, metadata)
    else:
        encoder = encode
        if precision.startswith("q4"):
            if not ggml:
                raise ValueError(f"{precision} needs --ggml /path/to/libggml-base.so")
            encoder = ggml_encoder(ggml)
        scratch = output.with_suffix(".scratch")
        try:
            write_gguf(output, retype(chosen, precision, scratch, stored_type, encoder), metadata, GGML_TYPES)
        finally:
            scratch.unlink(missing_ok=True)
    print(f"SHA-256 {sha256(output)}  {output}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("assets", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--precision", choices=PRECISIONS, default="f32")
    parser.add_argument("--ggml", help="libggml-base.so, for q4_0 and q4_k")
    args = parser.parse_args()
    try:
        convert(args.assets, args.output, args.precision, args.ggml)
    except (OSError, ValueError, KeyError) as error:
        parser.exit(1, f"{error}\n")


if __name__ == "__main__":
    main()
