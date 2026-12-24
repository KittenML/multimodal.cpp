#!/usr/bin/env python3
"""Convert the pinned NVIDIA Nemotron 3.5 ASR streaming checkpoint to GGUF.

  convert_nemotron_asr_gguf.py ASSETS OUT.gguf [--precision f32|f16|bf16|q8_0]
ASSETS holds config.json, processor_config.json, tokenizer.json and model.safetensors.

f32 copies every tensor bit for bit and needs no dependencies; the others need numpy. Norms and biases stay F32.
f16 and bf16 store the matrices in that type. q8_0 stores the linear and LSTM matrices in Q8_0 and keeps the
pointwise convolutions in F16, as the publisher's converter does (Q8_0 there can turn speech into blank runs).
Convolution kernels and the token embedding are F16 in every converted pack: ggml has no other kernel for them.
"""
import argparse
import hashlib
import json
import math
import struct
from pathlib import Path

from safetensors_to_gguf import ALIGN, TYPES, string, tensors, write_gguf

CONVERTER_VERSION = "1"
PRECISIONS = ("f32", "f16", "bf16", "q8_0")
GGML_TYPES = {**TYPES, "F16": 1, "Q8_0": 8}
PUBLISHER = "nvidia/nemotron-3.5-asr-streaming-0.6b"
REVISION = "ea30d66debe3740a08b573244286791d423d6b3e"
CHECKPOINT_SHA256 = "9eebdd6590289cb3030f310858f3df93256600a800a3e8200c5993d5f967e174"
TENSORS = 655
# The runner's sizes are compiled in, so any other value is a different model.
MODEL = dict(vocab_size=13088, blank_token_id=13087, decoder_hidden_size=640, num_decoder_layers=2,
             max_symbols_per_step=10, num_prompts=128, prompt_intermediate_size=2048, default_prompt_id=101,
             hidden_act="relu")
ENCODER = dict(hidden_size=1024, num_hidden_layers=24, num_attention_heads=8, intermediate_size=4096,
               conv_kernel_size=9, num_mel_bins=128, subsampling_factor=8, subsampling_conv_channels=256,
               subsampling_conv_kernel_size=3, subsampling_conv_stride=2, sliding_window=57, scale_input=False,
               attention_bias=False, convolution_bias=False, hidden_act="silu",
               supported_num_lookahead_tokens=[3, 0, 6, 13], default_num_lookahead_tokens=3)
FRONTEND = dict(feature_size=128, sampling_rate=16000, hop_length=160, n_fft=512, win_length=400, preemphasis=0.97)


def expect(source, values, wanted):
    for key, value in wanted.items():
        if values.get(key) != value:
            raise ValueError(f"{source}: {key} is {values.get(key)!r}, this runner supports {value!r}")


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def stored_type(name, shape, precision):
    """The GGUF type of one tensor in a pack of the given precision."""
    if precision == "f32" or len(shape) < 2 or not (name.endswith(".weight") or name.startswith("decoder.lstm.weight_")):
        return "F32"
    if "depthwise_conv" in name or "subsampling.conv_in" in name or "embedding" in name or (
            "subsampling" in name and "pointwise_conv" in name):
        return "F16"
    if precision == "q8_0" and "pointwise_conv" in name:
        return "F16"
    return precision.upper()


def encode(values, dtype, row):
    """F32 values as the bytes ggml reads for dtype; row is the length of the tensor's first ggml dimension."""
    import numpy as np
    if dtype == "F16":
        return values.astype("<f2").tobytes()
    if dtype == "BF16":  # round to nearest even, as ggml does
        bits = values.view("<u4")
        return ((bits + 0x7FFF + ((bits >> 16) & 1)) >> 16).astype("<u2").tobytes()
    # Q8_0: per 32 values an F16 scale, then int8, as ggml's quantize_row_q8_0_ref.
    if row % 32:
        raise ValueError(f"Q8_0 needs rows of a multiple of 32, not {row}")
    blocks = values.reshape(-1, 32)
    scale = np.abs(blocks).max(axis=1) / np.float32(127)
    inverse = np.divide(np.float32(1), scale, out=np.zeros_like(scale), where=scale != 0)
    out = np.empty(len(blocks), dtype=[("d", "<f2"), ("q", "i1", 32)])
    out["d"] = scale
    scaled = (blocks * inverse[:, None]).astype(np.float64)
    out["q"] = np.sign(scaled) * np.floor(np.abs(scaled) + 0.5)  # halves away from zero, as roundf
    return out.tobytes()


def retype(chosen, precision, scratch, stored_type=stored_type, encode=encode):
    """The tensors in their stored types; converted bytes go to the scratch file."""
    import numpy as np
    result, offset = [], 0
    with scratch.open("wb") as out:
        for name, spec, shard, base in chosen:
            dtype = stored_type(name, spec["shape"], precision)
            if dtype == "F32":
                result.append((name, spec, shard, base))
                continue
            begin, end = spec["data_offsets"]
            values = np.fromfile(shard, "<f4", (end - begin) // 4, offset=base + begin)
            data = encode(values, dtype, spec["shape"][-1])
            out.write(data)
            result.append((name, {"dtype": dtype, "shape": spec["shape"], "data_offsets": [offset, offset + len(data)]},
                           scratch, 0))
            offset += len(data)
    return result


def convert(assets, output, precision="f32"):
    config = json.loads((assets / "config.json").read_text())
    processor = json.loads((assets / "processor_config.json").read_text(encoding="utf-8"))
    tokenizer = json.loads((assets / "tokenizer.json").read_text(encoding="utf-8"))
    expect("config.json", config, MODEL)
    expect("config.json encoder_config", config["encoder_config"], ENCODER)
    expect("processor_config.json", processor["feature_extractor"], FRONTEND)

    vocab = tokenizer["model"]["vocab"]
    pieces = [piece for piece, _ in sorted(vocab.items(), key=lambda item: item[1])]
    if sorted(vocab.values()) != list(range(MODEL["blank_token_id"])):
        raise ValueError(f"tokenizer.json: expected ids 0..{MODEL['blank_token_id'] - 1}")
    special = sorted(token["id"] for token in tokenizer["added_tokens"]
                     if token["special"] and token["id"] < MODEL["blank_token_id"])
    languages = processor["prompt_dictionary"]
    if languages.get("auto") != MODEL["default_prompt_id"] or max(languages.values()) >= MODEL["num_prompts"]:
        raise ValueError("processor_config.json: unexpected prompt dictionary")

    source = assets / "model.safetensors"
    checkpoint = sha256(source)
    if checkpoint != CHECKPOINT_SHA256:
        raise ValueError(f"model.safetensors: SHA-256 mismatch for {REVISION}")
    chosen = list(tensors(source))
    for name, spec, _, _ in chosen:
        begin, end = spec["data_offsets"]
        if spec["dtype"] != "F32" or end - begin != 4 * math.prod(spec["shape"]):
            raise ValueError(f"{name}: expected a dense F32 tensor")
    if len(chosen) != TENSORS:
        raise ValueError(f"{len(chosen)} tensors, expected {TENSORS}")

    def text(key, value):
        return (key, 8, string(value))

    def strings(key, values):  # 9: array, of 8: string
        return (key, 9, struct.pack("<IQ", 8, len(values)) + b"".join(string(v) for v in values))

    def ints(key, values):  # 9: array, of 5: int32
        return (key, 9, struct.pack("<IQ", 5, len(values)) + struct.pack(f"<{len(values)}i", *values))

    names = sorted(languages)
    metadata = [
        ("general.alignment", 4, struct.pack("<I", ALIGN)),
        text("general.architecture", "nemotron_asr"),
        text("general.name", "Nemotron 3.5 ASR Streaming 0.6B"),
        text("general.license", "openmdw-1.1"),
        text("general.source.url", f"https://huggingface.co/{PUBLISHER}/tree/{REVISION}"),
        text("nemotron_asr.converter_version", CONVERTER_VERSION),
        text("nemotron_asr.source_sha256", checkpoint),
        strings("nemotron_asr.tokens", pieces),
        ints("nemotron_asr.special_tokens", special),
        strings("nemotron_asr.languages", names),
        ints("nemotron_asr.language_prompts", [languages[name] for name in names]),
    ]
    if precision == "f32":
        write_gguf(output, chosen, metadata)
    else:
        scratch = output.with_suffix(".scratch")
        try:
            write_gguf(output, retype(chosen, precision, scratch), metadata, GGML_TYPES)
        finally:
            scratch.unlink(missing_ok=True)
    print(f"SHA-256 {sha256(output)}  {output}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("assets", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--precision", choices=PRECISIONS, default="f32")
    args = parser.parse_args()
    try:
        convert(args.assets, args.output, args.precision)
    except (OSError, ValueError, KeyError) as error:
        parser.exit(1, f"{error}\n")


if __name__ == "__main__":
    main()
