#!/usr/bin/env python3
"""openbmb/VoxCPM2 (Apache-2.0) -> the GGUF files models/voxcpm2 loads.

  voxcpm2-<type>.gguf      text-semantic LM, residual LM, local encoder, local DiT, projections and tokenizer
  voxcpm2-vae-<type>.gguf  the causal audio VAE (16 kHz encoder, 48 kHz decoder)

  python -I tools/convert_voxcpm2_gguf.py <model dir> <out dir> [--types bf16,f32,f16,q8_0] [--vae-types f32,f16]

Vectors stay F32 in every type; matrices take the file's type (bf16 is the release's own). The VAE's weight norm is
fused and each convolution is stored as the matrix the runtime multiplies with. Needs torch, safetensors, numpy, gguf.
"""
import argparse
import json
import math
import pathlib

import gguf
import numpy as np
import torch
from safetensors import safe_open

T = gguf.GGMLQuantizationType
TYPES = {"f32": T.F32, "f16": T.F16, "bf16": T.BF16, "q8_0": T.Q8_0}


class Writer:
    def __init__(self, path, arch):
        self.path = path
        self.w = gguf.GGUFWriter(str(path), arch)

    def add(self, name, value, qtype=T.F32):
        """`value` is a float32 array in torch's order, [out, in] for a matrix."""
        assert len(name) < 64, name
        value = np.ascontiguousarray(value, dtype=np.float32)
        if qtype == T.F32:
            self.w.add_tensor(name, value)
        elif qtype == T.F16:
            self.w.add_tensor(name, value.astype(np.float16))
        else:
            data = gguf.quants.quantize(value, qtype)
            self.w.add_tensor(name, data, raw_dtype=qtype)

    def close(self):
        self.w.write_header_to_file()
        self.w.write_kv_data_to_file()
        self.w.write_tensors_to_file()
        self.w.close()
        print(self.path, self.path.stat().st_size, flush=True)


# ------------------------------------------------------------------------------------------------ transformers


def lm_name(name):
    """HF tensor name -> GGUF name."""
    for old, new in (
        ("base_lm.", "base."),
        ("residual_lm.", "res."),
        ("feat_encoder.encoder.", "enc."),
        ("feat_encoder.", "enc."),
        ("feat_decoder.estimator.decoder.", "dit."),
        ("feat_decoder.estimator.", "dit."),
        ("embed_tokens", "embed"),
        ("layers.", ""),
        ("self_attn.q_proj", "q"),
        ("self_attn.k_proj", "k"),
        ("self_attn.v_proj", "v"),
        ("self_attn.o_proj", "o"),
        ("mlp.gate_proj", "gate"),
        ("mlp.up_proj", "up"),
        ("mlp.down_proj", "down"),
        ("post_attention_layernorm", "post_norm"),
        ("input_layernorm", "in_norm"),
        ("delta_time_mlp.linear_", "delta"),
        ("time_mlp.linear_", "time"),
        ("_proj.", "."),
        ("enc_to_lm.", "proj.enc_lm."),
        ("lm_to_dit.", "proj.lm_dit."),
        ("res_to_dit.", "proj.res_dit."),
        ("fusion_concat.", "proj.fusion."),
        ("fsq_layer.", "fsq."),
        ("stop_head.", "stop.head."),
    ):
        name = name.replace(old, new)
    return name.replace("stop.weight", "stop.proj.weight").replace("stop.bias", "stop.proj.bias")


def tokenizer_kv(w, path):
    tok = json.loads(path.read_text(encoding="utf-8"))
    model = tok["model"]
    assert model["type"] == "BPE" and model["byte_fallback"] and tok["pre_tokenizer"] is None
    added = {a["id"]: a["content"] for a in tok["added_tokens"]}
    ids = {i: t for t, i in model["vocab"].items()}
    ids.update(added)
    tokens = [ids[i] for i in range(len(ids))]
    w.add_string("tokenizer.ggml.model", "voxcpm2")
    w.add_array("tokenizer.ggml.tokens", tokens)
    w.add_array("tokenizer.ggml.merges", [m if isinstance(m, str) else " ".join(m) for m in model["merges"]])
    w.add_array("voxcpm2.added_tokens", sorted(added))


def convert_model(release, out, kind):
    writer = Writer(out / f"voxcpm2-{kind}.gguf", "voxcpm2")
    tokenizer_kv(writer.w, release / "tokenizer.json")
    names = set()
    with safe_open(release / "model.safetensors", framework="pt") as sd:
        for key in sorted(sd.keys()):
            value = sd.get_tensor(key).to(torch.float32)
            name = lm_name(key)
            if key == "feat_encoder.special_token":
                value, name = value.reshape(-1), "enc.special"
            assert name not in names, name
            names.add(name)
            matrix = value.ndim == 2 and name != "stop.head.weight"
            writer.add(name, value.numpy(), TYPES[kind] if matrix else T.F32)
    assert len(names) == 577, len(names)
    rope = json.loads((release / "config.json").read_text())["lm_config"]["rope_scaling"]
    # positions stay below original_max_position_embeddings, where LongRoPE uses the short factors and no scaling
    writer.add("rope.factors", np.array(rope["short_factor"]))
    writer.close()


# ------------------------------------------------------------------------------------------------ audio VAE


def fused(sd, key):
    """torch.nn.utils.weight_norm: w = g * v / ||v||, the norm over every dimension but the first."""
    g, v = sd[key + ".weight_g"].double(), sd[key + ".weight_v"].double()
    # an exact sum: torch's norm changes in its last bits with the thread count, and the file's hash with it
    norm = torch.tensor([math.sqrt(math.fsum((row * row).tolist())) for row in v.flatten(1)], dtype=torch.float64)
    return g * v / norm.reshape(g.shape)


def taps(w):
    """A dense convolution [out, in, k] -> [out, k * in]: the matrix over its k shifted inputs, tap by tap."""
    return w.permute(0, 2, 1).reshape(w.shape[0], -1)


def upsample(w):
    """A transposed convolution [in, out, 2s] as one matrix over (previous, current) input -> s output frames."""
    s = w.shape[2] // 2
    previous = w[:, :, s:].permute(2, 1, 0).reshape(s * w.shape[1], w.shape[0])
    current = w[:, :, :s].permute(2, 1, 0).reshape(s * w.shape[1], w.shape[0])
    return torch.cat([previous, current], dim=1)


def convert_vae(release, out, kind):
    sd = torch.load(release / "audiovae.pth", map_location="cpu", weights_only=True, mmap=True)
    sd = sd.get("state_dict", sd)
    config = json.loads((release / "config.json").read_text())["audio_vae_config"]
    assert config["encoder_rates"] == [2, 5, 8, 8] and config["decoder_rates"] == [8, 6, 5, 2, 2, 2]
    assert config["out_sample_rate"] == 48000 and config["sr_bin_boundaries"] == [20000, 30000, 40000]
    writer = Writer(out / f"voxcpm2-vae-{kind}.gguf", "voxcpm2-vae")
    used = {"decoder.sr_bin_boundaries"}

    def take(key):
        used.add(key)
        return sd[key]

    def matrix(name, value):
        writer.add(name, value.to(torch.float32).numpy(), TYPES[kind])

    def vector(name, value):
        writer.add(name, value.to(torch.float32).reshape(-1).numpy())

    def conv(key):
        used.update((key + ".weight_g", key + ".weight_v"))
        return fused(sd, key)

    def snake(name, key):
        alpha = take(key + ".alpha").double().reshape(-1)
        vector(name + ".alpha", alpha)
        vector(name + ".inv", 1.0 / (alpha + 1e-9))

    def unit(name, prefix):
        # snake, depthwise dilated k7, snake, 1x1
        snake(name + ".s1", prefix + "0")
        w = conv(prefix + "1")
        assert w.shape[1] == 1 and w.shape[2] == 7, w.shape
        matrix(name + ".dw", w[:, 0, :].T)  # [7, channels]
        vector(name + ".dw_bias", take(prefix + "1.bias"))
        snake(name + ".s2", prefix + "2")
        matrix(name + ".pw", conv(prefix + "3")[:, :, 0])
        vector(name + ".pw_bias", take(prefix + "3.bias"))

    matrix("enc.in", taps(conv("encoder.block.0")))
    vector("enc.in_bias", take("encoder.block.0.bias"))
    for b in range(4):
        prefix = f"encoder.block.{b + 1}.block."
        for u in range(3):
            unit(f"enc.{b}.{u}", f"{prefix}{u}.block.")
        snake(f"enc.{b}.s", prefix + "3")
        matrix(f"enc.{b}.down", taps(conv(prefix + "4")))
        vector(f"enc.{b}.down_bias", take(prefix + "4.bias"))
    matrix("enc.mu", taps(conv("encoder.fc_mu")))
    vector("enc.mu_bias", take("encoder.fc_mu.bias"))

    w = conv("decoder.model.0")
    assert w.shape == (64, 1, 7)
    matrix("dec.in_dw", w[:, 0, :].T)
    vector("dec.in_dw_bias", take("decoder.model.0.bias"))
    matrix("dec.in_pw", conv("decoder.model.1")[:, :, 0])
    vector("dec.in_pw_bias", take("decoder.model.1.bias"))
    for b in range(6):
        layer = b + 2
        prefix = f"decoder.model.{layer}.block."
        # the sample-rate condition of the block, taken at the model's 48 kHz (bin 3)
        vector(f"dec.{b}.scale", take(f"decoder.sr_cond_model.{layer}.scale_embed.weight")[3])
        vector(f"dec.{b}.shift", take(f"decoder.sr_cond_model.{layer}.bias_embed.weight")[3])
        snake(f"dec.{b}.s", prefix + "0")
        w = conv(prefix + "1")
        assert w.shape[2] == 2 * config["decoder_rates"][b], w.shape
        matrix(f"dec.{b}.up", upsample(w))
        vector(f"dec.{b}.up_bias", take(prefix + "1.bias"))
        for u in range(3):
            unit(f"dec.{b}.{u}", f"{prefix}{u + 2}.block.")
    snake("dec.out.s", "decoder.model.8")
    matrix("dec.out", taps(conv("decoder.model.9")))
    vector("dec.out_bias", take("decoder.model.9.bias"))
    # fc_logvar is the only weight inference does not read
    left = set(sd) - used
    assert left == {"encoder.fc_logvar." + s for s in ("bias", "weight_g", "weight_v")}, sorted(left)[:20]
    writer.close()


def self_check():
    """The two matrix forms against torch's convolutions, on random weights."""
    torch.manual_seed(0)
    c_in, c_out, s, n = 4, 3, 5, 7
    w = torch.randn(c_in, c_out, 2 * s, dtype=torch.float64)
    x = torch.randn(1, c_in, n, dtype=torch.float64)
    ref = torch.nn.functional.conv_transpose1d(x, w, stride=s)[0, :, : n * s]
    previous = torch.cat([torch.zeros(c_in, 1, dtype=torch.float64), x[0, :, :-1]], dim=1)
    ours = upsample(w) @ torch.cat([previous, x[0]], dim=0)  # [s * out, n]
    ours = ours.T.reshape(n * s, c_out).T
    assert torch.allclose(ref, ours), "transposed convolution"
    w = torch.randn(c_out, c_in, 2 * s, dtype=torch.float64)
    x = torch.randn(1, c_in, n * s, dtype=torch.float64)
    ref = torch.nn.functional.conv1d(torch.nn.functional.pad(x, (s, 0)), w, stride=s)[0]
    padded = torch.cat([torch.zeros(c_in, s, dtype=torch.float64), x[0]], dim=1)
    blocks = padded.T.reshape(n + 1, s * c_in).T
    ours = taps(w) @ torch.cat([blocks[:, :-1], blocks[:, 1:]], dim=0)
    assert torch.allclose(ref, ours), "strided convolution"
    assert math.isclose(float(fused({"a.weight_g": torch.full((2, 1), 3.0), "a.weight_v": torch.ones(2, 4)}, "a")[0, 0]), 1.5)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("release", type=pathlib.Path)
    ap.add_argument("out", type=pathlib.Path)
    ap.add_argument("--types", default="bf16,f32,f16,q8_0")
    ap.add_argument("--vae-types", default="f32,f16")
    args = ap.parse_args()
    self_check()
    args.out.mkdir(parents=True, exist_ok=True)
    for kind in filter(None, args.types.split(",")):
        convert_model(args.release, args.out, kind)
    for kind in filter(None, args.vae_types.split(",")):
        convert_vae(args.release, args.out, kind)


if __name__ == "__main__":
    main()
