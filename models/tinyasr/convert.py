#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Convert a TinyASR model (https://huggingface.co/TelegramMessenger/TinyASR) to one GGUF for multimodal.cpp.

Float32 checkpoint (checkpoints/float32/<model>/: model.safetensors or model.dequantized.safetensors, config.json or
runtime_config.json, tokens.json, and eou_head.dequantized.safetensors when the model has one):
    convert.py CHECKPOINT_DIR OUT.gguf --vad silero_vad.onnx --type f32|f16|bf16|q8_0|q4_k [--ggml libggml-base.so]
The publisher's INT4 pack, bit for bit:
    convert.py MODEL.tzf[.gz] OUT.gguf --vad silero_vad.onnx --type int4
--ggml is needed for f16, bf16, q8_0 and q4_k: ggml's own converters write those values.
"""
import argparse
import re
import ctypes
import gzip
import json
import math
import struct
from pathlib import Path

import numpy as np

# The reading of TZF files and the Zapformer projection scale follow the publisher's export and reader scripts.


def read_tzf(path):
    raw = path.read_bytes()
    data = gzip.decompress(raw) if path.suffix == ".gz" else raw
    pos = 0

    def take(n):
        nonlocal pos
        if n < 0 or pos + n > len(data):
            raise ValueError("truncated model file")
        pos += n
        return data[pos - n:pos]

    def num(fmt):
        return struct.unpack("<" + fmt, take(struct.calcsize("<" + fmt)))[0]

    def string():
        return take(num("H")).decode("utf-8")

    magic = take(4)
    if magic not in (b"TZF3", b"TZF4", b"TZF5", b"TZF6", b"TZF7"):
        raise ValueError(f"unsupported model format {magic!r}")
    cfg = {string(): num("i") for _ in range(num("I"))}
    text = {string(): string() for _ in range(num("I"))}
    tensors = {}
    for _ in range(num("I")):
        name = string()
        kind, ndim = num("B"), num("B")
        shape = [num("I") for _ in range(ndim)]
        count = math.prod(shape)
        if kind == 0:
            take(-pos % 4)
            tensors[name] = np.frombuffer(take(count * 4), "<f4").reshape(shape).astype(np.float32)
            continue
        bits, group, half = num("B"), num("I"), num("B")
        if kind != 1 or bits not in (4, 8) or group < 1 or ndim < 1:
            raise ValueError(f"bad tensor {name}")
        rows, cols = shape[0], count // shape[0]
        padded = (cols + group - 1) // group * group
        take(-pos % 4)
        codes = take((rows * padded * bits + 7) // 8)
        take(-pos % 4)
        scales = np.frombuffer(take(rows * padded // group * (2 if half else 4)), "<f2" if half else "<f4")
        if bits == 8:
            q = np.frombuffer(codes, np.int8)
        else:
            b = np.frombuffer(codes, np.uint8)
            q = np.empty(b.size * 2, np.int8)
            q[0::2] = (b & 15).astype(np.int8) - 8
            q[1::2] = (b >> 4).astype(np.int8) - 8
        q = q[:rows * padded].reshape(rows, padded)
        tensors[name] = Packed(shape, q, scales.reshape(rows, padded // group), group, bool(half), bits)
    pieces = [string() for _ in range(num("I"))]
    return cfg, text, tensors, pieces


class Packed:
    """Integer codes (rows x padded row) with one scale per `group` values of a row, as the TZF file stores them."""

    def __init__(self, shape, codes, scales, group, half, bits):
        self.shape, self.codes, self.scales = tuple(shape), codes, scales
        self.group, self.half, self.bits = group, half, bits

    def f32(self):
        cols = math.prod(self.shape[1:])
        w = self.codes.astype(np.float32) * np.repeat(self.scales.astype(np.float32), self.group, axis=1)
        return w[:, :cols].reshape(self.shape)


def f32(x):
    return x.f32() if isinstance(x, Packed) else np.asarray(x, np.float32)


OUTPUT_ROWS = ("decoder.embedding.weight", "joiner.output_linear.weight", "joiner.output_linear.bias")


def fit_vocabulary(cfg, tensors, pieces, pack_bias=None):
    """Make the output rows of a float32 checkpoint those of the publisher's model file. Some checkpoints leave out
    the vocabulary blocks that hold only "<unused>" pieces (the publisher's train/dequantize.py removes them; the
    languages of such a file all write the first block): their rows come back as ones the decoder never picks. The uz
    checkpoint has one language more than its model file: the model file's output bias says which to leave out."""
    rows = tensors[OUTPUT_ROWS[2]].shape[0]
    count = len(pieces)
    if rows == count:
        return
    size, shared = cfg.get("lang_size", 0), cfg.get("shared", 0)
    wrong = f"the checkpoint has {rows} output rows for {count} pieces"
    if not size or any(tensors[k].shape[0] != rows for k in OUTPUT_ROWS):
        raise ValueError(wrong)
    blocks = [range(i, i + size) for i in range(shared, count, size)]
    if rows < count:
        keep = list(range(shared))
        for block in blocks:
            if any(pieces[i] != "<unused>" for i in block):
                keep.extend(block)
        if len(keep) != rows:
            raise ValueError(wrong)
        for name in OUTPUT_ROWS:
            full = np.full((count, *tensors[name].shape[1:]), -1e9 if name.endswith("bias") else 0, np.float32)
            full[keep] = tensors[name]
            tensors[name] = full
        return
    if pack_bias is None:
        raise ValueError(wrong + "; give the publisher's model file with --pack to say which rows it keeps")
    bias = tensors[OUTPUT_ROWS[2]]
    keep, languages = list(range(shared)), []
    for block in blocks:
        same = [i for i in range(shared, rows, size) if np.array_equal(bias[i:i + size], pack_bias[block.start:block.stop])]
        if len(same) != 1:
            raise ValueError(wrong + " and the model file's output bias does not say which to keep")
        keep.extend(range(same[0], same[0] + size))
        languages.append((same[0] - shared) // size)
    for name in OUTPUT_ROWS:
        tensors[name] = tensors[name][keep]
    for name in ("lang_embed.weight", "lang_dec.weight"):  # one row for each language, in the order of the blocks
        if name in tensors:
            tensors[name] = tensors[name][languages]


def read_checkpoint(folder, pack=None):
    from safetensors.numpy import load_file
    model = next(p for p in (folder / "model.safetensors", folder / "model.dequantized.safetensors") if p.exists())
    tensors = {k: v.astype(np.float32) for k, v in load_file(str(model)).items()}
    head = folder / "eou_head.dequantized.safetensors"
    if head.exists():
        tensors.update({k if k.startswith("eou_head.") else "eou_head." + k: v.astype(np.float32)
                        for k, v in load_file(str(head)).items()})
    conf = folder / "runtime_config.json"
    conf = json.loads((conf if conf.exists() else folder / "config.json").read_text())
    cfg = conf["runtime_config"]
    text = dict(conf.get("text_config", {}))
    pieces = json.loads((folder / "tokens.json").read_text())
    if isinstance(pieces, dict):
        pieces = [p for p, _ in sorted(pieces.items(), key=lambda kv: kv[1])]
    if cfg.get("arch") == 1 or text.get("arch") == "zapformer":
        for k in list(tensors):
            if k.startswith("encoder.encoders.") and k.endswith(".proj.weight"):
                w = tensors[k]
                tensors[k] = w * ((w.shape[1] ** -0.5) / 0.3)
    bias = None if pack is None else np.asarray(read_tzf(pack)[2][OUTPUT_ROWS[2]], np.float32)
    fit_vocabulary(cfg, tensors, pieces, bias)
    return cfg, text, tensors, pieces


def read_vad(path):
    import onnx
    from onnx import numpy_helper
    found = {}

    def walk(graph):
        for t in graph.initializer:
            found[t.name] = numpy_helper.to_array(t)
        for node in graph.node:
            for a in node.attribute:
                if node.op_type == "Constant" and a.name == "value":
                    found[node.output[0]] = numpy_helper.to_array(a.t)
                if a.HasField("g"):
                    walk(a.g)

    walk(onnx.load(str(path)).graph)
    prefix = "16k/" if "16k/stft.forward_basis_buffer" in found else "If_0_then_branch__Inline_0__"
    w = lambda n: np.asarray(found[prefix + n], np.float32)
    out = {"vad.basis": w("stft.forward_basis_buffer").reshape(258, 256)}
    for i in range(4):
        conv = w(f"encoder.{i}.reparam_conv.weight")
        out[f"vad.conv{i}.w"] = conv.reshape(conv.shape[0], -1)
        out[f"vad.conv{i}.b"] = w(f"encoder.{i}.reparam_conv.bias")
    out["vad.ih"] = w("decoder.rnn.weight_ih")
    out["vad.hh"] = w("decoder.rnn.weight_hh")
    out["vad.bias"] = w("decoder.rnn.bias_ih") + w("decoder.rnn.bias_hh")
    out["vad.out.w"] = w("decoder.decoder.2.weight").reshape(-1)
    out["vad.out.b"] = w("decoder.decoder.2.bias").reshape(-1)
    return out


def layout(cfg, tensors):
    """The publisher's tensor names -> ours, as (name -> (tensor, kind)). kind: "mat" is a matrix-multiply weight that
    takes the file's precision, "f32" stays as it is."""
    zap = cfg.get("arch") == 1
    out = {}
    used = set()

    def get(name):
        used.add(name)
        return tensors[name]

    def put(new, value, kind="f32"):
        out[new] = (value, kind)

    def vec(new, old):
        put(new, f32(get(old)).reshape(-1))

    def linear(new, old, bias=True):
        t = get(old + ".weight")
        rows_cols = (t.shape[0], math.prod(t.shape[1:]))  # a 1x1 convolution's weight is a matrix too
        put(new + ".w", Packed(rows_cols, t.codes, t.scales, t.group, t.half, t.bits) if isinstance(t, Packed) else t.reshape(rows_cols), "mat")
        if bias:
            vec(new + ".b", old + ".bias")

    def biasnorm(new, old):
        vec(new + ".b", old + ".bias")
        vec(new + ".s", old + ".log_scale")

    # front end: 3 convolutions, a ConvNeXt block and a projection
    embed = "encoder_embed."
    for i, k in enumerate((0, 3, 5) if zap else (0, 4, 7)):
        put(f"embed.conv{i}.w", f32(get(f"{embed}conv.{k}.weight")))
        vec(f"embed.conv{i}.b", f"{embed}conv.{k}.bias")
    dw = f32(get(embed + "convnext.depthwise_conv.weight"))
    put("embed.dw.w", dw.reshape(128, 49).T.copy())  # tap major: the graph keeps the channels fastest
    vec("embed.dw.b", embed + "convnext.depthwise_conv.bias")
    linear("embed.pw1", embed + "convnext.pointwise_conv1")
    linear("embed.pw2", embed + "convnext.pointwise_conv2")
    # PyTorch flattens (channel, frequency); the graph's activations are (frequency, channel): permute the columns.
    w = get(embed + "out.weight")
    d0 = w.shape[0]
    perm = np.array([(p % 128) * 19 + p // 128 for p in range(19 * 128)])
    if isinstance(w, Packed) and w.group >= 19 * 128:
        w = Packed((d0, 19 * 128), w.codes[:, perm], w.scales, w.group, w.half, w.bits)
    else:
        w = f32(w).reshape(d0, -1)[:, perm]
    put("embed.out.w", w, "mat")
    vec("embed.out.b", embed + "out.bias")
    if not zap:
        biasnorm("embed.norm", embed + "out_norm")

    for s in range(cfg["n_stacks"]):
        base = f"encoder.encoders.{s}"
        if zap:
            proj = get(base + ".proj.weight")
            put(f"enc.{s}.proj.w", proj, "mat")
            put(f"enc.{s}.proj_t.w", f32(proj).T.copy(), "mat")
            vec(f"enc.{s}.input_scale", base + ".input_scale")
            vec(f"enc.{s}.residual", base + ".residual_scales")
        elif cfg[f"downsampling_factor.{s}"] != 1:
            vec(f"enc.{s}.down", base + ".downsample.bias")
            vec(f"enc.{s}.combine", base + ".out_combiner.bypass_scale")
            base += ".encoder"
        for l in range(cfg[f"num_encoder_layers.{s}"]):
            p, n = f"{base}.layers.{l}.", f"enc.{s}.{l}."
            if zap:
                linear(n + "ff1.in", p + "feed_forward1.in_proj")
                linear(n + "ff1.out", p + "feed_forward1.out_proj")
                vec(n + "attn.norm.scale", p + "self_attn.in_norm.scale")
                vec(n + "attn.norm.eps", p + "self_attn.in_norm.eps")
                linear(n + "attn.qkp", p + "self_attn.qkp_in_proj")
                rel = f32(get(p + "self_attn.rel_pos.weight"))
                put(n + "attn.rel.w", rel.reshape(-1, 128))  # (heads * pos_head_dim) x 2 frequencies of 64
                linear(n + "attn.vg", p + "self_attn.vg_in_proj")
                vec(n + "attn.wm", p + "self_attn.weighted_mean.weights")
                linear(n + "attn.out", p + "self_attn.out_proj")
                if cfg[f"cnn_module_kernel.{s}"]:
                    c = p + "conv_module."
                    linear(n + "conv.in", c + "in_proj")
                    dw = f32(get(c + "depthwise_conv.weight"))
                    put(n + "conv.dw.w", dw.reshape(dw.shape[0], -1).T.copy())
                    vec(n + "conv.wm", c + "weighted_mean.weights")
                    linear(n + "conv.out", c + "out_proj")
                    linear(n + "ff2.in", p + "feed_forward2.in_proj")
                    linear(n + "ff2.out", p + "feed_forward2.out_proj")
                for f in ("scale", "offset", "ballast_rms", "ballast_frames"):
                    vec(n + "norm." + f, p + "norm." + f)
                continue
            linear(n + "attnw.in", p + "self_attn_weights.in_proj")
            linear(n + "attnw.pos", p + "self_attn_weights.linear_pos", bias=False)
            for i in (1, 2, 3):
                linear(n + f"ff{i}.in", p + f"feed_forward{i}.in_proj")
                linear(n + f"ff{i}.out", p + f"feed_forward{i}.out_proj")
            linear(n + "nonlin.in", p + "nonlin_attention.in_proj")
            linear(n + "nonlin.out", p + "nonlin_attention.out_proj")
            for i in (1, 2):
                linear(n + f"sa{i}.in", p + f"self_attn{i}.in_proj")
                linear(n + f"sa{i}.out", p + f"self_attn{i}.out_proj")
                c = p + f"conv_module{i}."
                linear(n + f"conv{i}.in", c + "in_proj")
                linear(n + f"conv{i}.out", c + "out_proj")
                for part, key in (("causal", "causal_conv"), ("chunk", "chunkwise_conv")):
                    k = f32(get(c + f"depthwise_conv.{key}.weight"))
                    put(n + f"conv{i}.{part}.w", k.reshape(k.shape[0], -1).T.copy())
                    vec(n + f"conv{i}.{part}.b", c + f"depthwise_conv.{key}.bias")
                scale = f32(get(c + "depthwise_conv.chunkwise_conv_scale"))  # (2, dim, kernel) -> (2, kernel, dim)
                put(n + f"conv{i}.scale", scale.reshape(2, cfg[f"encoder_dim.{s}"], -1).transpose(0, 2, 1).copy())
            biasnorm(n + "norm", p + "norm")
            vec(n + "bypass", p + "bypass.bypass_scale")
            vec(n + "mid", p + "bypass_mid.bypass_scale")
    if zap:
        vec("enc.outnorm.scale", "encoder.out_norm.scale")
        vec("enc.outnorm.eps", "encoder.out_norm.eps")
    else:
        vec("enc.down", "encoder.downsample_output.bias")

    put("lang.enc", f32(get("lang_embed.weight")))
    if "lang_dec.weight" in tensors:
        put("lang.dec", f32(get("lang_dec.weight")))
    put("dec.emb", get("decoder.embedding.weight"), "mat")
    put("dec.conv.w", f32(get("decoder.conv.weight")))
    if "decoder.conv2_dw.weight" in tensors:
        dw = f32(get("decoder.conv2_dw.weight"))
        put("dec.conv2.dw.w", dw.reshape(dw.shape[0], -1))
        vec("dec.conv2.dw.b", "decoder.conv2_dw.bias")
        linear("dec.conv2.in", "decoder.conv2_in")
        linear("dec.conv2.out", "decoder.conv2_out", bias=False)
        vec("dec.conv2.gate", "decoder.conv2_gate.g")
    if "decoder.lstm.weight_ih_l0" in tensors:
        put("dec.lstm.ih", get("decoder.lstm.weight_ih_l0"), "mat")
        put("dec.lstm.hh", get("decoder.lstm.weight_hh_l0"), "mat")
        put("dec.lstm.b", f32(get("decoder.lstm.bias_ih_l0")) + f32(get("decoder.lstm.bias_hh_l0")))
        put("dec.lstm.proj", get("decoder.lstm_proj.weight"), "mat")
        vec("dec.lstm.gate", "decoder.lstm_gate_m.g")
    linear("join.enc", "joiner.encoder_proj")
    linear("join.dec", "joiner.decoder_proj")
    linear("join.out", "joiner.output_linear")
    if "joiner.duration_linear.weight" in tensors:
        linear("join.dur", "joiner.duration_linear")
    if "eou_head.e.0.weight" in tensors:
        for new, old in (("head.e", "e.0"), ("head.d", "d.0"), ("head.out0", "out.0"), ("head.out2", "out.2"),
                         ("head.att", "att")):
            linear(new, "eou_head." + old)
        put("head.pos", f32(get("eou_head.pos")))
    skip = ("simple_am_proj", "simple_lm_proj", "ctc_output", "attention_decoder")
    left = [k for k in tensors if k not in used and not k.startswith(skip) and not k.endswith(".bypass_scale")]
    if left:
        print("not used:", left)
    return out


def ggml_quantizer(path):
    lib = ctypes.CDLL(str(path))
    lib.ggml_quantize_chunk.restype = ctypes.c_size_t
    lib.ggml_quantize_chunk.argtypes = [ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int64,
                                        ctypes.c_int64, ctypes.c_int64, ctypes.c_void_p]
    lib.ggml_row_size.restype = ctypes.c_size_t
    lib.ggml_row_size.argtypes = [ctypes.c_int, ctypes.c_int64]

    def quantize(type_id, x):
        x = np.ascontiguousarray(x, np.float32)
        rows, cols = x.shape
        out = np.zeros((rows, lib.ggml_row_size(type_id, cols)), np.uint8)
        lib.ggml_quantize_chunk(type_id, x.ctypes.data, out.ctypes.data, 0, rows, cols, None)
        return out

    return quantize


def q4_0(p):
    """INT4 codes with a half-precision scale per 64 values as Q4_0: blocks of 32 with the group's scale, values q + 8,
    element j of a block in the low nibble of byte j and element j + 16 in the high one."""
    rows, cols = p.codes.shape
    scales = np.repeat(p.scales, p.group // 32, axis=1).astype("<f2")
    blocks = (p.codes.reshape(rows, cols // 32, 32) + 8).astype(np.uint8)
    out = np.zeros((rows, cols // 32, 18), np.uint8)
    out[..., :2] = scales[..., None].view(np.uint8).reshape(rows, cols // 32, 2)
    out[..., 2:] = blocks[..., :16] | (blocks[..., 16:] << 4)
    return out.reshape(rows, -1)


def q8_0(p):
    rows, cols = p.codes.shape
    scales = np.repeat(p.scales, p.group // 32, axis=1).astype("<f2")
    out = np.zeros((rows, cols // 32, 34), np.uint8)
    out[..., :2] = scales[..., None].view(np.uint8).reshape(rows, cols // 32, 2)
    out[..., 2:] = p.codes.reshape(rows, cols // 32, 32).view(np.uint8)
    return out.reshape(rows, -1)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("source", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--vad", type=Path, required=True, help="silero_vad.onnx (MIT, shipped by the publisher)")
    ap.add_argument("--type", default="f32", choices=["f32", "f16", "bf16", "q8_0", "q4_k", "int4"])
    ap.add_argument("--ggml", type=Path, help="libggml-base of this build")
    ap.add_argument("--pack", type=Path, help="the publisher's .tzf file of a checkpoint with other output rows (uz)")
    ap.add_argument("--q4-k-everywhere", action="store_true",
                    help="q4_k: every matrix in Q4_K, not only the feed-forward layers (the en-ru-uk file is made this way)")
    args = ap.parse_args()

    import gguf
    T = gguf.GGMLQuantizationType
    packed = not args.source.is_dir()
    if packed != (args.type == "int4"):
        ap.error("int4 converts the publisher's .tzf pack; the other types convert a float32 checkpoint folder")
    cfg, text, tensors, pieces = read_tzf(args.source) if packed else read_checkpoint(args.source, args.pack)
    if len(pieces) < cfg.get("shared", 0) + cfg["n_langs"] * cfg.get("lang_size", 0):
        raise ValueError("fewer pieces than the languages use")
    named = layout(cfg, tensors)
    for name, value in read_vad(args.vad).items():
        named[name] = (value, "f32")

    quantize = None
    if args.type in ("f16", "bf16", "q8_0", "q4_k"):
        if not args.ggml:
            ap.error(f"--type {args.type} needs --ggml")
        quantize = ggml_quantizer(args.ggml)

    w = gguf.GGUFWriter(str(args.out), "tinyasr")
    w.add_string("general.license", "apache-2.0")
    zap = cfg.get("arch") == 1
    w.add_string("tinyasr.encoder", "zapformer" if zap else "zipformer")
    w.add_string("tinyasr.precision", args.type)
    for k in ("n_stacks", "left_context", "chunk", "context", "n_langs"):
        w.add_uint32("tinyasr." + k, cfg[k])
    w.add_uint32("tinyasr.shared", cfg.get("shared", 0))
    w.add_uint32("tinyasr.lang_size", cfg.get("lang_size", 0))
    w.add_uint32("tinyasr.first_block_all", cfg.get("first_block_all", 1))
    w.add_uint32("tinyasr.dec_conv2_k", max(cfg.get("dec_conv2_k", 0), 0))
    w.add_uint32("tinyasr.pos_dim", cfg.get("pos_dim", 0))
    w.add_uint32("tinyasr.output_downsampling_factor", cfg.get("output_downsampling_factor", 2))
    for k in ("encoder_dim", "num_encoder_layers", "downsampling_factor", "num_heads", "query_head_dim",
              "value_head_dim", "pos_head_dim", "cnn_module_kernel"):
        w.add_array("tinyasr." + k, [int(cfg[f"{k}.{s}"]) for s in range(cfg["n_stacks"])])
    for key in ("", ".full_stop", ".quotes", ".own", ".units", ".ends", ".trim"):
        values = []
        for i in range(cfg["n_langs"]):
            value = text.get(f"lang.{i}{key}", "")
            if not key and not value:
                raise ValueError(f"no lang.{i} code (a TZF1/TZF2 pack; convert a current one)")
            if key == ".units" and not value and cfg.get(f"lang.{i}.syllables"):
                value = "khmer"
            values.append(value or ("." if key == ".full_stop" else "word" if key == ".units" else "-"))
        w.add_array("tinyasr.lang" + key.replace(".", "_"), values)  # "-": none
    vad_on = float(text.get("vad_on", 0.5))
    w.add_float32("tinyasr.vad_on", vad_on)
    w.add_float32("tinyasr.vad_off", float(text.get("vad_off", vad_on * 0.7 if "vad_on" in text else 0.35)))
    w.add_array("tinyasr.pieces", pieces)

    types = {"f16": T.F16, "bf16": T.BF16, "q8_0": T.Q8_0, "q4_k": T.Q4_K}
    total = {}
    for name, (value, kind) in named.items():
        if isinstance(value, Packed):
            cols = value.codes.shape[1]
            exact = kind == "mat" and value.half and value.group % 32 == 0 and cols == math.prod(value.shape[1:]) \
                and name not in ("dec.emb", "join.out.w")
            if exact:
                data, qtype = (q4_0(value), T.Q4_0) if value.bits == 4 else (q8_0(value), T.Q8_0)
                w.add_tensor(name, data, raw_dtype=qtype)
                total[qtype.name] = total.get(qtype.name, 0) + data.nbytes
                continue
            if kind == "mat" and value.bits == 8 and value.group >= cols and len(value.shape) == 2:
                # one f32 scale per row: int8 codes and the scales, exact
                codes = np.ascontiguousarray(value.codes[:, :value.shape[1]])
                w.add_tensor(name, codes, raw_dtype=T.I8)
                w.add_tensor(name + ".scale", value.scales[:, 0].astype(np.float32))
                total["I8"] = total.get("I8", 0) + codes.nbytes
                continue
            value = value.f32()
        value = np.ascontiguousarray(value, np.float32)
        qtype = types.get(args.type) if kind == "mat" and value.ndim == 2 else None
        # Only the feed-forward layers in Q4_K: with more of the weights in it, some files lose words (Slovenian: 17.4%
        # word errors against 8.1% with float32; 9.0% like this).
        if qtype == T.Q4_K and not args.q4_k_everywhere and not re.match(r"enc\.\d+\.\d+\.ff\d\.", name):
            qtype = T.Q8_0
        if qtype in (T.Q8_0, T.Q4_K) and value.shape[1] % (256 if qtype == T.Q4_K else 32):
            qtype = T.Q8_0 if value.shape[1] % 32 == 0 else None
        if qtype is None:
            w.add_tensor(name, value)
            total["F32"] = total.get("F32", 0) + value.nbytes
        else:
            data = quantize(int(qtype), value)
            w.add_tensor(name, data, raw_dtype=qtype)
            total[qtype.name] = total.get(qtype.name, 0) + data.nbytes
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()
    print(args.out, len(named), "tensors;", {k: f"{v / 2**20:.1f} MiB" for k, v in total.items()},
          f"file {args.out.stat().st_size / 2**20:.1f} MiB")


if __name__ == "__main__":
    main()
