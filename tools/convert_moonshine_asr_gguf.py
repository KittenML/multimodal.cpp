#!/usr/bin/env python3
"""Convert a pinned Moonshine Streaming checkpoint to GGUF.

  convert_moonshine_asr_gguf.py CHECKPOINT_DIR OUT.gguf [--type f32|f16|bf16|q8_0]

CHECKPOINT_DIR holds config.json, tokenizer.json and model.safetensors from moonshine-ai/moonshine-streaming-*.
--type sets the matrix weights (linear and convolution layers and the token table); position embeddings, norms and
biases stay F32. ggml cannot quantize everything, so q8_0 keeps the convolutions, the frame projection and the token
table in F16 and matrices whose rows do not fill a block in F32, tensor for tensor as audio.cpp's 8-bit pack does.
Needs gguf, numpy and safetensors.
"""
import argparse
import hashlib
import json
from pathlib import Path

import gguf
import numpy as np
from safetensors import safe_open



def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--type", default="f32", choices=["f32", "f16", "bf16", "q8_0"])
    args = parser.parse_args()

    config = json.loads((args.checkpoint / "config.json").read_text())
    if config.get("model_type") != "moonshine_streaming":
        raise SystemExit("not a Moonshine Streaming checkpoint")
    encoder = config["encoder_config"]
    rope = config["rope_parameters"]
    weights = args.checkpoint / "model.safetensors"
    digest = hashlib.sha256()
    with weights.open("rb") as f:
        for block in iter(lambda: f.read(1 << 24), b""):
            digest.update(block)

    tokenizer = json.loads((args.checkpoint / "tokenizer.json").read_text())
    vocab = tokenizer["model"]["vocab"]
    pieces = [""] * config["vocab_size"]
    for piece, i in vocab.items():
        pieces[i] = piece
    special = []
    for token in tokenizer["added_tokens"]:
        pieces[token["id"]] = token["content"]
        if token["special"]:
            special.append(token["id"])

    out = gguf.GGUFWriter(args.output, "moonshine_streaming")
    out.add_name(args.checkpoint.name)
    out.add_string("general.license", "mit")
    out.add_string("moonshine.source_sha256", digest.hexdigest())
    out.add_string("moonshine.weight_type", args.type)
    for prefix, block, head in (("encoder", encoder, encoder["head_dim"]), ("decoder", config, config["head_dim"])):
        out.add_uint32(f"moonshine.{prefix}.embedding_length", block["hidden_size"])
        out.add_uint32(f"moonshine.{prefix}.block_count", block["num_hidden_layers"])
        out.add_uint32(f"moonshine.{prefix}.attention.head_count", block["num_attention_heads"])
        out.add_uint32(f"moonshine.{prefix}.attention.head_dim", head)
        out.add_uint32(f"moonshine.{prefix}.feed_forward_length", block["intermediate_size"])
        if block["num_key_value_heads"] != block["num_attention_heads"]:
            raise SystemExit("grouped attention heads are not supported")
    out.add_array("moonshine.encoder.window_past", [w[0] for w in encoder["sliding_windows"]])
    out.add_array("moonshine.encoder.window_future", [w[1] for w in encoder["sliding_windows"]])
    out.add_uint32("moonshine.decoder.rope.dimension_count",
                   int(config["head_dim"] * rope.get("partial_rotary_factor", 1.0)))
    out.add_float32("moonshine.decoder.rope.freq_base", rope["rope_theta"])
    out.add_uint32("moonshine.max_positions", config["max_position_embeddings"])
    out.add_uint32("moonshine.bos_token_id", config["decoder_start_token_id"])
    out.add_uint32("moonshine.eos_token_id", config["eos_token_id"])
    out.add_array("tokenizer.ggml.tokens", pieces)
    out.add_array("moonshine.special_tokens", special)

    matrix = {"f32": gguf.GGMLQuantizationType.F32, "f16": gguf.GGMLQuantizationType.F16,
              "bf16": gguf.GGMLQuantizationType.BF16, "q8_0": gguf.GGMLQuantizationType.Q8_0}[args.type]
    with safe_open(weights, framework="pt") as f:
        for name in sorted(f.keys()):
            value = f.get_tensor(name).float().numpy()
            short = name.removeprefix("model.")
            kind = matrix
            if value.ndim < 2 or "pos_emb" in name:
                kind = gguf.GGMLQuantizationType.F32
            elif kind == gguf.GGMLQuantizationType.Q8_0 and ("embedder" in name or "embed_tokens" in name):
                # ggml has no quantized convolution; audio.cpp's 8-bit pack keeps these, and the token table, in F16
                kind = gguf.GGMLQuantizationType.F16
            elif ".conv" in name and kind == gguf.GGMLQuantizationType.BF16:
                kind = gguf.GGMLQuantizationType.F32  # nor a BF16 one
            if kind == gguf.GGMLQuantizationType.Q8_0 and value.shape[-1] % 32:
                kind = gguf.GGMLQuantizationType.F32  # rows that do not fill whole blocks: F32, as in audio.cpp's pack
            if ".conv" in name and value.ndim == 3:
                value = value.transpose(2, 0, 1)  # [out, in, taps] -> [taps, out, in]: ggml reads [in, out, taps]
            data = np.ascontiguousarray(value if value.ndim else value.reshape(1), dtype=np.float32)
            if kind == gguf.GGMLQuantizationType.F32:
                out.add_tensor(short, data)
            elif kind == gguf.GGMLQuantizationType.F16:
                out.add_tensor(short, data.astype(np.float16))
            else:
                packed = gguf.quants.quantize(data, kind)
                out.add_tensor(short, packed, raw_dtype=kind)
    out.write_header_to_file()
    out.write_kv_data_to_file()
    out.write_tensors_to_file()
    out.close()
    print(args.output, args.output.stat().st_size)


if __name__ == "__main__":
    main()
