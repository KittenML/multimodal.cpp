#!/usr/bin/env python3
"""Official ZONOS3-Mini weights -> the three GGUF files models/zonos3 loads.

  backbone: lm/zonos3_mini/model.pth + superbpe8192.json + gguf/voices/*.embedding.npy
  codec:    autoencoder/generator.pt + autoencoder/heads/keep2_plain/step_0050000.pt
  speaker:  speaker_encoders/ownmect_s2/ckpt_0037.pth

  python -I tools/convert_zonos3_gguf.py <release dir> <out dir> [--types q4_0,q8_0,f16,bf16,f32] [--parts backbone,codec,speaker]

Precision rules are the publisher's: `q4_0` = its post-training mix (`ptq`): routed experts Q4_0, GDN in_proj and
attention projections Q8_0, other matrices F16; `q8_0` = all matrices Q8_0 except head, embeddings, routers, AttnRes queries and speaker projection
(F16); vectors and the GDN convolution stay F32. The codec is F16 matrices (`--codec-type f32` for the training dtype).
Needs torch, numpy, gguf.
"""
import argparse
import json
import pathlib

import gguf
import numpy as np
import torch

T = gguf.GGMLQuantizationType


def load(path, *keys):
    state = torch.load(path, map_location="cpu", weights_only=False, mmap=True)
    for key in keys:
        state = state[key]
    return state


def f32(t):
    return t.detach().to(torch.float32).contiguous().numpy()


class Writer:
    def __init__(self, path, arch):
        self.path = path
        self.w = gguf.GGUFWriter(str(path), arch)

    def add(self, name, value, qtype=T.F32):
        value = np.ascontiguousarray(value, dtype=np.float32)
        if qtype == T.F32:
            self.w.add_tensor(name, value)
        elif qtype == T.F16:
            self.w.add_tensor(name, value.astype(np.float16))
        else:
            flat = value.reshape(-1, value.shape[-1])
            data = gguf.quants.quantize(flat, qtype)
            data = data.reshape(value.shape[:-1] + (data.shape[-1],))
            self.w.add_tensor(name, data, raw_dtype=qtype)

    def close(self):
        self.w.write_header_to_file()
        self.w.write_kv_data_to_file()
        self.w.write_tensors_to_file()
        self.w.close()
        print(self.path, self.path.stat().st_size, flush=True)


# ------------------------------------------------------------------------------------------------ backbone


def backbone_type(kind, name):
    """The stored type of a 2-D or 3-D matrix (publisher rules; `name` is the GGUF name)."""
    whole = {"f32": T.F32, "f16": T.F16, "bf16": T.BF16}
    if kind in whole:
        return whole[kind]
    if name.startswith("cond_embd."):
        return T.F16
    if kind == "q4_0":
        if "_exps" in name:
            return T.Q4_0
        mixer = ("gdn_in", "attn_output", "attn_q", "attn_k", "attn_v", "attn_gate")
        return T.Q8_0 if name.startswith("blk.") and name.split(".")[2] in mixer else T.F16
    keep = ("output.weight", "text_embd.weight", "attnres_q.weight", "speaker_proj.weight")
    if name in keep or name.startswith("audio_embd.") or name.endswith(".router.weight"):
        return T.F16
    return T.Q8_0


def backbone_tensors(sd):
    """(GGUF name, F32 array) for every tensor of the release state dict; matrices keep torch's [out, in] order."""
    for i in range(10):
        yield f"audio_embd.{i}.weight", sd[f"multi_embedder.embedders.{i}.weight"]
    yield "text_embd.weight", sd["multi_embedder.embedders.10.weight"]
    yield "output_norm.weight", sd["out_norm.weight"]
    yield "output.weight", sd["multi_output.weight"]
    yield "attnres_q.weight", sd["block_attnres_queries"]
    yield "speaker_proj.weight", sd["speaker_projection.weight"]
    yield "speaker_proj.bias", sd["speaker_projection.bias"]
    for i in range(3):
        yield f"cond_embd.{i}.weight", sd[f"condition_embeddings.{i}.weight"]
    for i in range(11):
        p, b = f"layers.{i}.", f"blk.{i}."
        yield b + "attn_norm.weight", sd[p + "attention_norm.weight"]
        yield b + "ffn_norm.weight", sd[p + "ffn_norm.weight"]
        yield b + "attn_output.weight", sd[p + "attention.wo.weight"]
        a = p + "attention."
        if a + "in_proj.weight" in sd:
            yield b + "gdn_in.weight", sd[a + "in_proj.weight"]
            yield b + "gdn_norm.weight", sd[a + "out_weight"]
            yield b + "gdn_A_log", sd[a + "A_log"]
            yield b + "gdn_dt_bias", sd[a + "dt_bias"]
            yield b + "gdn_conv.weight", sd[a + "conv.weight"].squeeze(1).T  # [taps, channels]
        else:
            yield b + "attn_q.weight", sd[a + "wq.weight"]
            yield b + "attn_k.weight", sd[a + "wkv.weight"][0]
            yield b + "attn_v.weight", sd[a + "wkv.weight"][1]
            yield b + "attn_temp", sd[a + "temp"].reshape(-1)
            yield b + "attn_gate.weight", sd[a + "gater.weight"]
        f = p + "feed_forward."
        if f + "w_in.weight" in sd:
            yield b + "ffn_up.weight", sd[f + "w_in.weight"][0]
            yield b + "ffn_gate.weight", sd[f + "w_in.weight"][1]
            yield b + "ffn_down.weight", sd[f + "w_out.weight"]
        else:
            gate_up = sd[f + "experts.gate_up_proj"]
            half = gate_up.shape[1] // 2
            yield b + "ffn_gate_exps.weight", gate_up[:, :half]
            yield b + "ffn_up_exps.weight", gate_up[:, half:]
            yield b + "ffn_down_exps.weight", sd[f + "experts.down_proj"]
            yield b + "ffn_latent_down.weight", sd[f + "latent_down.weight"]
            yield b + "ffn_latent_up.weight", sd[f + "latent_up.weight"]
            yield b + "router.weight", sd[f + "router.router_linear.weight"]
            yield b + "router_norm.weight", sd[f + "router.rmsnorm_eda.weight"]
            yield b + "router_bias", sd[f + "router.balancing_biases"]


def tokenizer_kv(w, path):
    model = json.loads(path.read_text())["model"]
    vocab = sorted(model["vocab"].items(), key=lambda kv: kv[1])
    assert [i for _, i in vocab] == list(range(8192))
    merges = [m if isinstance(m, str) else " ".join(m) for m in model["merges"]]
    w.add_string("tokenizer.ggml.model", "superbpe")
    w.add_array("tokenizer.ggml.tokens", [t for t, _ in vocab])
    w.add_array("tokenizer.ggml.merges", merges)


def convert_backbone(release, out, kind):
    sd = load(release / "lm/zonos3_mini/model.pth")
    params = json.loads((release / "lm/zonos3_mini/params.json").read_text())
    params = params.get("model", params)
    assert (params["dim"], params["n_layers"], params["attention_pattern"]) == (1024, 11, "gdn3_global1")
    writer = Writer(out / f"zonos3-mini-{kind}.gguf", "zonos3")
    w = writer.w
    tokenizer_kv(w, release / "lm/zonos3_mini/tokenizer/superbpe8192.json")
    voices = sorted((release / "gguf/voices").rglob("*.embedding.npy"))
    names, table = [], []
    for path in voices:
        names.append(path.name.split("_")[0])
        table.append(np.load(path).reshape(192))
    if names:
        assert len(set(names)) == len(names), names
        w.add_array("zonos3.voices.names", names)
        w.add_array("zonos3.voices.languages", [p.parent.name for p in voices])
        writer.add("voice_embeddings", np.stack(table))
    seen = set()
    for name, tensor in backbone_tensors(sd):
        value = f32(tensor)
        vector = value.ndim == 1 or name.endswith("gdn_conv.weight")
        writer.add(name, value, T.F32 if vector else backbone_type(kind, name))
        seen.add(name)
    assert len(seen) == sum(1 for _ in backbone_tensors(sd))
    writer.close()


# ------------------------------------------------------------------------------------------------ codec

KEPT = {0: [0, 31], 2: [0, 11], 4: [0, 11], 6: [0, 11], 8: [0, 11]}
CONTEXT = {0: 150, 2: 300, 4: 480, 6: 480, 8: 480}


# Derived weights are computed in float64 and rounded once: float32 sums differ between CPUs by an ulp, and the files
# must come out byte for byte the same wherever they are converted.
def weight_norm(sd, key):
    g, v = sd[key + ".weight_g"].double(), sd[key + ".weight_v"].double()
    return g * v / v.flatten(1).norm(dim=1).reshape(g.shape)


def convert_codec(release, out, kind):
    gen = load(release / "autoencoder/generator.pt", "generator")
    head = load(release / "autoencoder/heads/keep2_plain/step_0050000.pt", "trainable")
    config = load(release / "autoencoder/heads/keep2_plain/step_0050000.pt", "config")["head"]
    assert config["n_ffts"] == [736, 2208] and {int(k): v for k, v in config["stage_layers"].items()} == KEPT
    matrix = {"f16": T.F16, "f32": T.F32}[kind]
    writer = Writer(out / f"zonos3-codec-{kind}.gguf", "zonos3-codec")

    def add(name, value):
        value = f32(value)
        writer.add(name, value, matrix if name.endswith(".weight") and value.ndim == 2 else T.F32)

    # RVQ decode: codebook rows through their output projection ([8, out]; `code @ proj + bias`)
    for i, key in enumerate(["quantizer.semantic_quantizer.quantizers.0"] + [f"quantizer.quantizer.quantizers.{i}" for i in range(9)]):
        add(f"vq.{i}.codebook", gen[key + ".codebook.weight"])
        add(f"vq.{i}.proj", weight_norm(gen, key + ".out_proj")[:, :, 0])
        add(f"vq.{i}.bias", gen[key + ".out_proj.bias"])

    def convnext(prefix, source, name):
        add(name + ".dw", source[prefix + "dwconv.weight"].squeeze(1).T)  # [taps, channels]
        add(name + ".dw_bias", source[prefix + "dwconv.bias"])
        add(name + ".norm", source[prefix + "norm.weight"])
        add(name + ".norm_bias", source[prefix + "norm.bias"])
        for k in (1, 2):
            add(f"{name}.pw{k}.weight", source[f"{prefix}pwconv{k}.weight"])
            add(f"{name}.pw{k}.bias", source[f"{prefix}pwconv{k}.bias"])

    for i in range(4):
        convnext(f"semantic_head.{i}.", gen, f"sem.{i}")
    add("sem.out.weight", weight_norm(gen, "semantic_head.4")[:, :, 0])
    add("sem.out.bias", gen["semantic_head.4.bias"])

    for stage, keep in KEPT.items():
        p = f"stages.{stage}."
        s = f"stage.{stage // 2}"
        add(s + ".in.weight", head[p + "input_proj.weight"])
        if p + "output_proj.weight" in head and stage != 8:
            add(s + ".out.weight", head[p + "output_proj.weight"])
        for j in range(len(keep)):
            q, n = f"{p}layers.{j}.", f"{s}.{j}."
            add(n + "norm1", head[q + "norm1.weight"])
            add(n + "norm1_bias", head[q + "norm1.bias"])
            add(n + "norm2", head[q + "norm2.weight"])
            add(n + "norm2_bias", head[q + "norm2.bias"])
            add(n + "qkv.weight", head[q + "qkv.weight"])
            add(n + "out.weight", head[q + "attention_out.weight"])
            add(n + "ffn1.weight", head[q + "ffn.0.weight"])
            add(n + "ffn2.weight", head[q + "ffn.3.weight"])
            add(n + "attn_scale", head[q + "attention_scale"])
            add(n + "ffn_scale", head[q + "ffn_scale"])
    for i in range(8):
        convnext(f"head.blocks.{i}.", head, f"head.{i}")
    add("head.norm", head["head.norm.weight"])
    add("head.norm_bias", head["head.norm.bias"])
    for i in range(2):
        add(f"head.out.{i}.weight", head[f"head.outs.{i}.weight"])
        add(f"head.out.{i}.bias", head[f"head.outs.{i}.bias"])
    writer.add("mixer", f32(head["head.mixer.weight"])[0])  # [2, 127]
    writer.add("resample", f32(gen["to_external.kernel"])[:, 0])  # [735 phases, 770 taps]
    writer.close()


# ------------------------------------------------------------------------------------------------ speaker


SPEAKER_NAMES = (
    ("feature_extractor.", ""), ("mect_block", "b"), ("cnn_block.", "cnn."), ("transformer.", "tf."),
    ("feed_forward.", "ff."), ("intermediate_dense.token_moe.", "moe."), ("attention.", "att."), ("shortcut.", "sc."),
    ("reduce_conv.", "reduce."), ("reduce_project.", "rproj."), ("pos_conv.pos_conv.", "pos."),
    ("expansion_project.0", "eproj"),
)


def convert_speaker(release, out):
    state = load(release / "speaker_encoders/ownmect_s2/ckpt_0037.pth", "modules", "spk_model")
    state = {k.removeprefix("model."): v.float() for k, v in state.items()
             if not k.startswith("bfbank.") and not k.endswith("num_batches_tracked")}
    writer = Writer(out / "zonos3-speaker.gguf", "zonos3-speaker")

    def rename(name):
        for old, new in SPEAKER_NAMES:
            name = name.replace(old, new)
        assert len(name) < 64, name
        return name

    norms = {k.removesuffix(".running_var") for k in state if k.endswith(".running_var")}
    for prefix in sorted(norms):  # BatchNorm (inference): y = x * scale + shift; a set's order changes every run
        scale = state[prefix + ".weight"].double() / torch.sqrt(state[prefix + ".running_var"].double() + 1e-5)
        writer.add(rename(prefix) + ".scale", f32(scale))
        writer.add(rename(prefix) + ".shift", f32(state[prefix + ".bias"].double() - state[prefix + ".running_mean"] * scale))
    for name, value in state.items():
        prefix = name.rsplit(".", 1)[0]
        if prefix in norms:
            continue
        if name.endswith(("conv1.weight", "conv2.weight")) or name == "feature_extractor.head.0.weight":
            # grouped 3x3: [out, in/group, freq, time] -> [groups, out/group, 9 * in/group]; both convs of a unit share
            # the group count, which conv2 (square) shows
            square = name.replace("conv1.weight", "conv2.weight")
            groups = 1 if "head" in name else state[square].shape[0] // state[square].shape[1]
            g = value.shape[1]
            value = value.reshape(groups, value.shape[0] // groups, g, 3, 3).permute(0, 1, 3, 4, 2)
            value = value.reshape(groups, value.shape[1], 9 * g)
        elif name.endswith("dense3.inputs_weights"):
            value, name = torch.softmax(value.double(), dim=1)[0, :, :, 0], "fuse"
        elif name.endswith("pos_conv.pos_conv.0.weight"):
            pass  # [channels, 1, taps]
        elif value.ndim > 2:
            value = value.reshape(value.shape[0], value.shape[1])
        writer.add(rename(name), f32(value))
    writer.close()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("release", type=pathlib.Path)
    ap.add_argument("out", type=pathlib.Path)
    ap.add_argument("--types", default="q4_0,q8_0,f16,bf16,f32")
    ap.add_argument("--codec-type", default="f16")
    ap.add_argument("--parts", default="backbone,codec,speaker")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    parts = args.parts.split(",")
    if "backbone" in parts:
        for kind in args.types.split(","):
            convert_backbone(args.release, args.out, kind)
    if "codec" in parts:
        convert_codec(args.release, args.out, args.codec_type)
    if "speaker" in parts:
        convert_speaker(args.release, args.out)


if __name__ == "__main__":
    main()
