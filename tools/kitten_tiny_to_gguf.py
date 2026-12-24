#!/usr/bin/env python3
"""Put a Kitten TTS 2 mini, nano or pico model into one GGUF for the native Lite engine.

fp32 comes from the model's float32 safetensors. int8 and int4 hold the exact weights of the published ONNX files
(weight-only quantisation: the engine dequantises them to float32 when it loads), moved into the engine's names and
layouts; the safetensors file gives those names, and each ONNX weight is matched to one of them by its values.

  python3 tools/kitten_tiny_to_gguf.py config.json MODEL.safetensors PACK(.tar|dir) OUT.gguf \\
      --model kitten-tts-2-{mini,nano,pico} --precision fp32|int8|int4 [--onnx MODEL-int8.onnx or -int4.onnx]
      [--int8-onnx MODEL-int8.onnx with int4: names int4's weights, which carry none and are rounded to float16]
  python3 tools/kitten_tiny_to_gguf.py --bundle G2P(.tar|dir) OUT.gguf    # the English pronunciation data

The graph and the weight names are those of kitten-inference's Kitten TTS 2 converter (Apache-2.0, KittenML).
Needs numpy; --onnx also needs the onnx package.
"""
from __future__ import annotations

import argparse
import json
import math
import struct
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from kitten08_to_gguf import pack_files, write  # noqa: E402


# ---- safetensors (numpy only) -----------------------------------------------------------------------------------
_ST_DTYPES = {"F32": np.float32, "F16": np.float16, "F64": np.float64, "I64": np.int64, "I32": np.int32,
              "I8": np.int8, "U8": np.uint8}


def load_safetensors(path):
    """{name: float32 array} from a .safetensors file (F32/F16/BF16)."""
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        header = json.loads(f.read(n))
        base = 8 + n
        out = {}
        for name, info in header.items():
            if name == "__metadata__":
                continue
            start, end = info["data_offsets"]
            f.seek(base + start)
            raw = f.read(end - start)
            dt = info["dtype"]
            if dt == "BF16":
                a = (np.frombuffer(raw, dtype=np.uint16).astype(np.uint32) << 16).view(np.float32)
            elif dt in _ST_DTYPES:
                a = np.frombuffer(raw, dtype=_ST_DTYPES[dt])
            else:
                raise ValueError(f"{path}: tensor {name} has unsupported dtype {dt}")
            out[name] = a.reshape(info["shape"]).astype(np.float32)
    return out


# ---- architecture ------------------------------------------------------------------------------------------------
def _nd(name, op, inputs, outputs, **kw):
    n = {"name": name, "op": op, "inputs": inputs if isinstance(inputs, list) else [inputs],
         "outputs": outputs if isinstance(outputs, list) else [outputs]}
    n.update(kw)
    return n


def dims(arch):
    """The graph's sizes from one model's config.json "architecture" entry."""
    dec, alb = arch["decoder"], arch["albert"]
    hid = int(arch["hidden_dim"])
    ups_init = int(dec["upsample_initial_channel"])
    if dec["type"] == "istftnet":                 # mini: kitten-tts istftnet.Decoder (fixed 1024-wide decoder)
        enc_ch, dec_hidden, mag = 1024, 1024, "softplus"
    elif dec["type"] == "istftnet_mini_2":        # nano, pico
        enc_ch = dec_hidden = ups_init
        mag = "exp"
    else:
        raise ValueError(f"unsupported decoder type {dec['type']!r}")
    if alb.get("num_hidden_groups", 1) != 1 or alb.get("inner_group_num", 1) != 1:
        raise ValueError("only ALBERT with one shared layer group is supported")
    if alb.get("hidden_act") not in ("gelu_new", "gelu_pytorch_tanh"):
        raise ValueError(f"unsupported ALBERT activation {alb.get('hidden_act')!r} (the engine has tanh GELU)")
    if len(dec["resblock_kernel_sizes"]) != len(dec["resblock_dilation_sizes"]):
        raise ValueError("resblock kernel and dilation lists differ in length")
    return dict(
        hidden=hid, n_layer=int(arch["n_layer"]), n_token=int(arch["n_token"]), style=int(arch["style_dim"]),
        max_dur=int(arch["max_dur"]), te_kernel=int(arch["text_encoder_kernel_size"]),
        bert_emb=int(alb["embedding_size"]), bert_hidden=int(alb["hidden_size"]), bert_ff=int(alb["intermediate_size"]),
        bert_heads=int(alb["num_attention_heads"]), bert_layers=int(alb["num_hidden_layers"]),
        bert_eps=float(alb.get("layer_norm_eps", 1e-12)),
        enc_ch=enc_ch, dec_hidden=dec_hidden, ups_init=ups_init, magnitude=mag,
        ups_rates=[int(x) for x in dec["upsample_rates"]], ups_kernels=[int(x) for x in dec["upsample_kernel_sizes"]],
        rb_kernels=[int(x) for x in dec["resblock_kernel_sizes"]],
        rb_dilations=[[int(y) for y in x] for x in dec["resblock_dilation_sizes"]],
        n_fft=int(dec["gen_istft_n_fft"]), hop=int(dec["gen_istft_hop_size"]),
    )


def _adain(name, x, s, out, C, Cs):
    return _nd(name, "ada_in1d_fp32", [x, s], [out], C=C, C_style=Cs)


def _resblk1d(p, din, dout, s, up, x, Cs):
    """kitten-tts AdainResBlk1d (prosody F0/N blocks, decoder encode/decode)."""
    n = [_adain(f"{p}_n1", x, s, f"{p}_n1t", din, Cs),
         _nd(f"{p}_r1", "leaky_relu_fp32", f"{p}_n1t", f"{p}_r1t", alpha=0.2)]
    c1_in = f"{p}_r1t"
    if up:
        n.append(_nd(f"{p}_pool", "conv_transpose1d_fp32", c1_in, f"{p}_pooled", C_in=din, C_out=din,
                     kernel_size=3, stride=2, padding=1, output_padding=1, groups=din))
        c1_in = f"{p}_pooled"
    n += [_nd(f"{p}_c1", "conv1d_fp32", c1_in, f"{p}_c1t", C_in=din, C_out=dout, kernel_size=3, stride=1, padding=1),
          _adain(f"{p}_n2", f"{p}_c1t", s, f"{p}_n2t", dout, Cs),
          _nd(f"{p}_r2", "leaky_relu_fp32", f"{p}_n2t", f"{p}_r2t", alpha=0.2),
          _nd(f"{p}_c2", "conv1d_fp32", f"{p}_r2t", f"{p}_c2t", C_in=dout, C_out=dout, kernel_size=3, stride=1,
              padding=1)]
    sc = x
    if up:
        n.append(_nd(f"{p}_sc_up", "upsample_nearest1d_fp32", x, f"{p}_sc_up_t", scale_factor=2))
        sc = f"{p}_sc_up_t"
    if din != dout:
        n.append(_nd(f"{p}_sc", "conv1d_fp32", sc, f"{p}_sc_t", C_in=din, C_out=dout, kernel_size=1, stride=1,
                     padding=0))
        sc = f"{p}_sc_t"
    n += [_nd(f"{p}_add", "add_fp32", [f"{p}_c2t", sc], f"{p}_addt"),
          _nd(f"{p}_sc2", "scale_fp32", f"{p}_addt", f"{p}_out", scalar=1.0 / math.sqrt(2))]
    return n, f"{p}_out"


def _resblock1(p, ch, k, dilations, s, x, Cs):
    """iSTFTNet AdaINResBlock1 (generator resblocks and noise blocks): AdaIN, Snake, dilated conv, twice, + skip."""
    n, cur = [], x
    for di, dil in enumerate(dilations):
        ip = f"{p}_d{di}"
        n += [_adain(f"{ip}_n1", cur, s, f"{ip}_n1t", ch, Cs),
              _nd(f"{ip}_sk1", "snake1d_fp32", f"{ip}_n1t", f"{ip}_sk1t"),
              _nd(f"{ip}_c1", "conv1d_fp32", f"{ip}_sk1t", f"{ip}_c1t", C_in=ch, C_out=ch, kernel_size=k, stride=1,
                  padding=(k * dil - dil) // 2, dilation=dil),
              _adain(f"{ip}_n2", f"{ip}_c1t", s, f"{ip}_n2t", ch, Cs),
              _nd(f"{ip}_sk2", "snake1d_fp32", f"{ip}_n2t", f"{ip}_sk2t"),
              _nd(f"{ip}_c2", "conv1d_fp32", f"{ip}_sk2t", f"{ip}_c2t", C_in=ch, C_out=ch, kernel_size=k, stride=1,
                  padding=(k - 1) // 2, dilation=1),
              _nd(f"{ip}_add", "add_fp32", [f"{ip}_c2t", cur], f"{ip}_out")]
        cur = f"{ip}_out"
    return n, cur


def build_arch(arch, model_name):
    """The engine graph (fp32) of one model. Inputs: phoneme_ids [T], style_dec [128], style_pred [128].
    Outputs: t_audio (waveform before any trimming) and t_dur (each token's summed duration bins; the frame count is
    max(1, round(t_dur / speed)))."""
    d = dims(arch)
    H, L, S = d["hidden"], d["n_layer"], d["style"]
    BH = d["bert_hidden"]
    nodes = [_nd("bert_embed", "bert_embeddings_fp32", "phoneme_ids", "t_emb", emb_size=d["bert_emb"]),
             _nd("bert_enc_proj", "seqgemm_fp32", "t_emb", "t_emb_proj", C_in=d["bert_emb"], C_out=BH)]
    cur = "t_emb_proj"
    for li in range(d["bert_layers"]):   # ALBERT: every layer is the same shared layer (same weight names)
        nodes += [_nd("bert_attn", "attention_fp32", cur, f"bl{li}_attn", embed_dim=BH, num_heads=d["bert_heads"]),
                  _nd(f"bl{li}_add1n", "add_fp32", [cur, f"bl{li}_attn"], f"bl{li}_add1"),
                  _nd("bert_attn_ln", "layernorm_fp32", f"bl{li}_add1", f"bl{li}_aln", eps=d["bert_eps"]),
                  _nd("bert_ff1", "seqgemm_fp32", f"bl{li}_aln", f"bl{li}_ff1", C_in=BH, C_out=d["bert_ff"], gelu=True),
                  _nd("bert_ff2", "seqgemm_fp32", f"bl{li}_ff1", f"bl{li}_ff2", C_in=d["bert_ff"], C_out=BH),
                  _nd(f"bl{li}_add2n", "add_fp32", [f"bl{li}_aln", f"bl{li}_ff2"], f"bl{li}_add2"),
                  _nd("bert_full_ln", "layernorm_fp32", f"bl{li}_add2", f"bl{li}_fln", eps=d["bert_eps"])]
        cur = f"bl{li}_fln"
    nodes.append(_nd("bert_enc", "seqgemm_fp32", cur, "t_bert_enc", C_in=BH, C_out=H))

    # text encoder
    nodes.append(_nd("te_embed", "embedding_fp32", "phoneme_ids", "t_te_emb", num_embeddings=d["n_token"],
                     embedding_dim=H))
    te = "t_te_emb"
    for ci in range(L):
        nodes += [_nd(f"te_conv_{ci}", "conv1d_fp32", te, f"t_te_c{ci}", C_in=H, C_out=H, kernel_size=d["te_kernel"],
                      stride=1, padding=(d["te_kernel"] - 1) // 2),
                  _nd(f"te_ln_{ci}", "layernorm_fp32", f"t_te_c{ci}", f"t_te_l{ci}", eps=1e-5),
                  _nd(f"te_relu_{ci}", "leaky_relu_fp32", f"t_te_l{ci}", f"t_te_a{ci}", alpha=0.2)]
        te = f"t_te_a{ci}"
    nodes.append(_nd("te_lstm", "lstm_fp32", te, "t_te", hidden_size=H // 2, bidirectional=True))

    # duration encoder
    nodes.append(_nd("de_cat_init", "concat1d_fp32", ["t_bert_enc", "style_pred"], "t_de_c0", C2=S))
    de = "t_de_c0"
    for li in range(L):
        nodes += [_nd(f"de_lstm_{li}", "lstm_fp32", de, f"t_de_lstm{li}", hidden_size=H // 2, bidirectional=True),
                  _nd(f"de_adaln_{li}", "ada_layer_norm_fp32", [f"t_de_lstm{li}", "style_pred"], f"t_de_aln{li}",
                      C=H, C_style=S),
                  _nd(f"de_cat_{li}", "concat1d_fp32", [f"t_de_aln{li}", "style_pred"], f"t_de_cat{li}", C2=S)]
        de = f"t_de_cat{li}"

    # durations
    nodes += [_nd("pred_lstm", "lstm_fp32", de, "t_pred_lstm", hidden_size=H // 2, bidirectional=True),
              _nd("dur_proj", "seqgemm_fp32", "t_pred_lstm", "t_dur_raw", C_in=H, C_out=d["max_dur"]),
              _nd("dur_sig", "sigmoid_fp32", "t_dur_raw", "t_dur_sig"),
              _nd("dur_sum", "sum_channels_fp32", "t_dur_sig", "t_dur"),
              _nd("len_reg_en", "length_regulate_fp32", [de, "t_dur"], "en"),
              _nd("len_reg_asr", "length_regulate_fp32", ["t_te", "t_dur"], "asr"),
              _nd("shared_lstm", "lstm_fp32", "en", "t_shared", hidden_size=H // 2, bidirectional=True)]

    # F0 and N
    for tag, proj, outname in (("f0b", "f0_proj", "t_f0"), ("nb", "n_proj", "t_n")):
        cur = "t_shared"
        for bi, (din, dout, up) in enumerate(((H, H, False), (H, H // 2, True), (H // 2, H // 2, False))):
            bl, cur = _resblk1d(f"{tag}{bi}", din, dout, "style_pred", up, cur, S)
            nodes += bl
        nodes.append(_nd(proj, "conv1d_fp32", cur, outname, C_in=H // 2, C_out=1, kernel_size=1, stride=1, padding=0))

    # decoder
    nodes += [_nd("dec_f0_conv", "conv1d_fp32", "t_f0", "t_f0d", C_in=1, C_out=1, kernel_size=3, stride=2, padding=1),
              _nd("dec_n_conv", "conv1d_fp32", "t_n", "t_nd", C_in=1, C_out=1, kernel_size=3, stride=2, padding=1),
              _nd("dec_cat_01", "concat1d_fp32", ["asr", "t_f0d"], "t_dec_cat01", C2=1),
              _nd("dec_cat_012", "concat1d_fp32", ["t_dec_cat01", "t_nd"], "t_dec_in", C2=1),
              _nd("asr_res", "conv1d_fp32", "asr", "t_asr_res", C_in=H, C_out=64, kernel_size=1, stride=1, padding=0),
              _nd("dec_ctx01", "concat1d_fp32", ["t_asr_res", "t_f0d"], "t_dec_ctx01", C2=1),
              _nd("dec_ctx012", "concat1d_fp32", ["t_dec_ctx01", "t_nd"], "t_dec_ctx", C2=1)]
    bl, x = _resblk1d("enc", H + 2, d["enc_ch"], "style_dec", False, "t_dec_in", S)
    nodes += bl
    ctx = 66
    widths = [(d["enc_ch"] + ctx, d["dec_hidden"], False)] * 3 + [(d["dec_hidden"] + ctx, d["ups_init"], True)]
    for di, (din, dout, up) in enumerate(widths):
        nodes.append(_nd(f"dec{di}_cat", "concat1d_fp32", [x, "t_dec_ctx"], f"t_dec{di}_in", C2=ctx))
        bl, x = _resblk1d(f"dec{di}", din, dout, "style_dec", up, f"t_dec{di}_in", S)
        nodes += bl

    # generator (iSTFTNet)
    rates, kernels, n_up = d["ups_rates"], d["ups_kernels"], len(d["ups_rates"])
    n_fft, hop = d["n_fft"], d["hop"]
    scale = math.prod(rates) * hop
    nodes += [_nd("gen_f0_up", "upsample_nearest1d_fp32", "t_f0", "t_f0_up", scale_factor=scale),
              _nd("gen_sine", "sine_gen_fp32", "t_f0_up", "t_sines", sample_rate=24000, harmonic_num=8, sine_amp=0.1,
                  voiced_threshold=10.0, noise_std=0.003, upsample_scale=scale, torch_order=True,
                  noise=True, noise_seed=0),
              _nd("gen_l_lin", "seqgemm_fp32", "t_sines", "t_har_lin", C_in=9, C_out=1),
              _nd("gen_l_tanh", "tanh_fp32", "t_har_lin", "t_har_src"),
              _nd("gen_stft", "stft_fp32", "t_har_src", "t_har", n_fft=n_fft, hop_size=hop, torch_stft=True)]
    nk = len(d["rb_kernels"])
    for i in range(n_up):
        cin, cout = d["ups_init"] // 2 ** i, d["ups_init"] // 2 ** (i + 1)
        nodes.append(_nd(f"gen_lr{i}", "leaky_relu_fp32", x, f"t_gen_lr{i}", alpha=0.1))
        if i + 1 < n_up:
            sf = math.prod(rates[i + 1:])
            nk_, ns_, np_ = sf * 2, sf, (sf + 1) // 2
        else:
            nk_, ns_, np_ = 1, 1, 0
        nodes.append(_nd(f"gen_nc{i}", "conv1d_fp32", "t_har", f"t_gen_nc{i}", C_in=n_fft + 2, C_out=cout,
                         kernel_size=nk_, stride=ns_, padding=np_))
        bl, nr = _resblock1(f"gen_nr{i}", cout, 7 if i + 1 < n_up else 11, [1, 3, 5], "style_dec", f"t_gen_nc{i}", S)
        nodes += bl
        nodes.append(_nd(f"gen_up{i}", "conv_transpose1d_fp32", f"t_gen_lr{i}", f"t_gen_up{i}", C_in=cin, C_out=cout,
                         kernel_size=kernels[i], stride=rates[i], padding=(kernels[i] - rates[i]) // 2))
        up = f"t_gen_up{i}"
        if i == n_up - 1:
            nodes.append(_nd(f"gen_pad{i}", "reflection_pad1d_fp32", up, f"t_gen_pad{i}"))
            up = f"t_gen_pad{i}"
        nodes.append(_nd(f"gen_add_n{i}", "add_fp32", [up, nr], f"t_gen_xn{i}"))
        outs = []
        for j, (rk, rd) in enumerate(zip(d["rb_kernels"], d["rb_dilations"])):
            bl, o = _resblock1(f"gen_rb{i}_{j}", cout, rk, rd, "style_dec", f"t_gen_xn{i}", S)
            nodes += bl
            outs.append(o)
        acc = outs[0]
        for j in range(1, nk):   # ((rb0 + rb1) + rb2) / nk, the reference's order
            name = f"t_gen_rb{i}_s" if j == nk - 1 else f"t_gen_rb{i}_s{j}"
            nodes.append(_nd(f"gen_rb{i}_sum{j}", "add_fp32", [acc, outs[j]], name))
            acc = name
        nodes.append(_nd(f"gen_rb{i}_avg", "scale_fp32", acc, f"t_gen_rb{i}", scalar=1.0 / nk))
        x = f"t_gen_rb{i}"
    bins = n_fft // 2 + 1
    final_ch = d["ups_init"] // 2 ** n_up
    nodes += [_nd("gen_final_lr", "leaky_relu_fp32", x, "t_gen_flr", alpha=0.01),
              _nd("gen_post", "conv1d_fp32", "t_gen_flr", "t_gen_post", C_in=final_ch, C_out=n_fft + 2, kernel_size=7,
                  stride=1, padding=3),
              _nd("gen_slice_mag", "slice_channels_fp32", "t_gen_post", "t_gen_mag", ch_start=0, ch_end=bins),
              _nd("gen_slice_phase", "slice_channels_fp32", "t_gen_post", "t_gen_phase", ch_start=bins,
                  ch_end=2 * bins),
              _nd("gen_mag", "softplus_fp32" if d["magnitude"] == "softplus" else "exp_fp32", "t_gen_mag", "t_spec"),
              _nd("gen_sin", "sin_fp32", "t_gen_phase", "t_phase"),
              _nd("gen_istft", "istft_fp32", ["t_spec", "t_phase"], "t_audio", n_fft=n_fft, hop_size=hop,
                  normalized=True)]
    return {"model": model_name,
            "inputs": [{"name": "phoneme_ids", "shape": [1, 0, 1, 1], "dtype": "float32"},
                       {"name": "style_dec", "shape": [1, 1, 1, S], "dtype": "float32"},
                       {"name": "style_pred", "shape": [1, 1, 1, S], "dtype": "float32"}],
            "outputs": [{"name": "t_audio"}, {"name": "t_dur"}],
            "nodes": nodes}


# ---- weights -----------------------------------------------------------------------------------------------------
def _wn(sd, p):
    if p + ".weight_g" not in sd:
        return sd[p + ".weight"]
    g, v = sd[p + ".weight_g"].astype(np.float64), sd[p + ".weight_v"].astype(np.float64)
    norm = np.sqrt((v.reshape(v.shape[0], -1) ** 2).sum(axis=1)).reshape(-1, *([1] * (v.ndim - 1)))
    return (g * v / np.maximum(norm, 1e-12)).astype(np.float32)


class Weights(dict):
    def add(self, name, arr):
        self.setdefault(name, np.ascontiguousarray(arr, dtype=np.float32))


class _Extractor:
    def __init__(self, sd, w):
        self.sd, self.w, self.used = sd, w, set()

    def t(self, key, required=True):
        if key not in self.sd:
            if required:
                raise KeyError(f"weights file has no tensor {key}")
            return None
        self.used.add(key)
        return self.sd[key]

    def conv(self, node, p, weight_norm=True):
        if weight_norm and p + ".weight_g" in self.sd:
            self.used.update({p + ".weight_g", p + ".weight_v"})
            self.w.add(f"{node}.weight", _wn(self.sd, p))
        else:
            self.w.add(f"{node}.weight", self.t(p + ".weight"))
        b = self.t(p + ".bias", required=False)
        if b is not None:
            self.w.add(f"{node}.bias", b)

    def linear(self, node, p):
        self.w.add(f"{node}.weight", self.t(p + ".weight"))
        b = self.t(p + ".bias", required=False)
        if b is not None:
            self.w.add(f"{node}.bias", b)

    def adain(self, node, p):
        self.linear(f"{node}.fc", p + ".fc")
        nw, nb = self.t(p + ".norm.weight", False), self.t(p + ".norm.bias", False)
        if nw is not None and not np.allclose(nw, 1.0):
            self.w.add(f"{node}.norm.weight", nw)
        if nb is not None and not np.allclose(nb, 0.0):
            self.w.add(f"{node}.norm.bias", nb)

    def lstm(self, node, p):
        for k in ("weight_ih_l0", "weight_hh_l0", "bias_ih_l0", "bias_hh_l0", "weight_ih_l0_reverse",
                  "weight_hh_l0_reverse", "bias_ih_l0_reverse", "bias_hh_l0_reverse"):
            self.w.add(f"{node}.{k}", self.t(f"{p}.{k}"))

    def resblk1d(self, node, p, din, dout, up):
        self.adain(f"{node}_n1", p + ".norm1")
        if up:
            self.conv(f"{node}_pool", p + ".pool")
        self.conv(f"{node}_c1", p + ".conv1")
        self.adain(f"{node}_n2", p + ".norm2")
        self.conv(f"{node}_c2", p + ".conv2")
        if din != dout:
            self.conv(f"{node}_sc", p + ".conv1x1")

    def resblock1(self, node, p, n_dil):
        for di in range(n_dil):
            ip = f"{node}_d{di}"
            self.adain(f"{ip}_n1", f"{p}.adain1.{di}")
            self.w.add(f"{ip}_sk1.alpha", self.t(f"{p}.alpha1.{di}").reshape(-1))
            self.conv(f"{ip}_c1", f"{p}.convs1.{di}")
            self.adain(f"{ip}_n2", f"{p}.adain2.{di}")
            self.w.add(f"{ip}_sk2.alpha", self.t(f"{p}.alpha2.{di}").reshape(-1))
            self.conv(f"{ip}_c2", f"{p}.convs2.{di}")


def stft_filters(n_fft):
    """CustomSTFT / torch.stft analysis filters: periodic Hann (float32, as torch.hann_window) times cos / -sin."""
    n = np.arange(n_fft)
    win = (0.5 - 0.5 * np.cos(2.0 * np.pi * n / n_fft)).astype(np.float32).astype(np.float64)
    ang = 2.0 * np.pi * np.outer(np.arange(n_fft // 2 + 1), n) / n_fft
    return (np.cos(ang) * win).astype(np.float32), (-np.sin(ang) * win).astype(np.float32)


def extract_weights(sd, arch):
    """{engine name: float32 array} of one model from its safetensors state dict."""
    d = dims(arch)
    w = Weights()
    e = _Extractor(sd, w)
    H, L = d["hidden"], d["n_layer"]
    for node_key, key in (("word_weight", "embeddings.word_embeddings.weight"),
                          ("pos_weight", "embeddings.position_embeddings.weight"),
                          ("layernorm.weight", "embeddings.LayerNorm.weight"),
                          ("layernorm.bias", "embeddings.LayerNorm.bias")):
        w.add(f"bert_embed.{node_key}", e.t("bert." + key))
    w.add("bert_embed.type_weight", e.t("bert.embeddings.token_type_embeddings.weight")[0:1].reshape(-1))
    e.linear("bert_enc_proj", "bert.encoder.embedding_hidden_mapping_in")
    al = "bert.encoder.albert_layer_groups.0.albert_layers.0"
    q, k, v = (e.t(f"{al}.attention.{n}.weight") for n in ("query", "key", "value"))
    w.add("bert_attn.w_qkv", np.concatenate([q, k, v], axis=0))
    w.add("bert_attn.b_qkv", np.concatenate([e.t(f"{al}.attention.{n}.bias") for n in ("query", "key", "value")]))
    w.add("bert_attn.w_proj", e.t(f"{al}.attention.dense.weight"))
    w.add("bert_attn.b_proj", e.t(f"{al}.attention.dense.bias"))
    e.linear("bert_ff1", f"{al}.ffn")
    e.linear("bert_ff2", f"{al}.ffn_output")
    w.add("bert_attn_ln.gamma", e.t(f"{al}.attention.LayerNorm.weight"))
    w.add("bert_attn_ln.beta", e.t(f"{al}.attention.LayerNorm.bias"))
    w.add("bert_full_ln.gamma", e.t(f"{al}.full_layer_layer_norm.weight"))
    w.add("bert_full_ln.beta", e.t(f"{al}.full_layer_layer_norm.bias"))
    e.linear("bert_enc", "bert_encoder")

    w.add("te_embed.weight", e.t("text_encoder.embedding.weight"))
    for ci in range(L):
        e.conv(f"te_conv_{ci}", f"text_encoder.cnn.{ci}.0")
        w.add(f"te_ln_{ci}.gamma", e.t(f"text_encoder.cnn.{ci}.1.gamma"))
        w.add(f"te_ln_{ci}.beta", e.t(f"text_encoder.cnn.{ci}.1.beta"))
    e.lstm("te_lstm", "text_encoder.lstm")
    for li in range(L):
        e.lstm(f"de_lstm_{li}", f"predictor.text_encoder.lstms.{2 * li}")
        e.linear(f"de_adaln_{li}.fc", f"predictor.text_encoder.lstms.{2 * li + 1}.fc")
    e.lstm("pred_lstm", "predictor.lstm")
    e.linear("dur_proj", "predictor.duration_proj.linear_layer")
    e.lstm("shared_lstm", "predictor.shared")
    for tag, src in (("f0b", "F0"), ("nb", "N")):
        for bi, (din, dout, up) in enumerate(((H, H, False), (H, H // 2, True), (H // 2, H // 2, False))):
            e.resblk1d(f"{tag}{bi}", f"predictor.{src}.{bi}", din, dout, up)
    e.conv("f0_proj", "predictor.F0_proj", weight_norm=False)
    e.conv("n_proj", "predictor.N_proj", weight_norm=False)

    e.conv("dec_f0_conv", "decoder.F0_conv")
    e.conv("dec_n_conv", "decoder.N_conv")
    e.conv("asr_res", "decoder.asr_res.0")
    e.resblk1d("enc", "decoder.encode", H + 2, d["enc_ch"], False)
    widths = [(d["enc_ch"] + 66, d["dec_hidden"], False)] * 3 + [(d["dec_hidden"] + 66, d["ups_init"], True)]
    for di, (din, dout, up) in enumerate(widths):
        e.resblk1d(f"dec{di}", f"decoder.decode.{di}", din, dout, up)

    g = "decoder.generator"
    e.linear("gen_l_lin", f"{g}.m_source.l_linear")
    nk = len(d["rb_kernels"])
    for i in range(len(d["ups_rates"])):
        e.conv(f"gen_nc{i}", f"{g}.noise_convs.{i}", weight_norm=False)
        e.resblock1(f"gen_nr{i}", f"{g}.noise_res.{i}", 3)
        e.conv(f"gen_up{i}", f"{g}.ups.{i}")
        for j in range(nk):
            e.resblock1(f"gen_rb{i}_{j}", f"{g}.resblocks.{i * nk + j}", len(d["rb_dilations"][j]))
    e.conv("gen_post", f"{g}.conv_post")
    wr, wi = stft_filters(d["n_fft"])
    w.add("gen_stft.w_real", wr)
    w.add("gen_stft.w_imag", wi)

    unused = sorted(k for k in sd if k not in e.used and not k.startswith("bert.pooler."))
    if unused:
        raise ValueError(f"weights the graph does not use (unsupported model variant?): {unused[:8]}")
    return w


# ---- int8 and int4: the ONNX files' own weights ------------------------------------------------------------------
def onnx_tensors(path):
    """The ONNX file's weights in the order its graph uses them: (values, q or None, each element's scale or None,
    bits, block). The int8 and int4 exports of one model use their weights in the same order."""
    import onnx
    from onnx import TensorProto, numpy_helper

    graph = onnx.load(str(path)).graph
    init = {t.name: t for t in graph.initializer}
    array = lambda name: numpy_helper.to_array(init[name])
    behind, dequantise = {}, {}  # behind: a DequantizeLinear or Cast output -> its initializer
    for node in graph.node:
        if node.op_type == "DequantizeLinear":
            dequantise[node.input[0]] = node
            behind[node.output[0]] = node.input[0]
        elif node.op_type == "Cast" and (node.input[0] in behind or node.input[0] in init):
            behind[node.output[0]] = behind.get(node.input[0], node.input[0])
    used = dict.fromkeys(behind.get(x, x) for node in graph.node
                         if node.op_type not in ("DequantizeLinear", "Cast") for x in node.input)
    out = []
    for name in used:
        t = init.get(name)
        if t is None or t.data_type not in (TensorProto.FLOAT, TensorProto.FLOAT16, TensorProto.INT8, TensorProto.INT4):
            continue
        node = dequantise.get(name)
        if node is None:
            out.append((array(name).astype(np.float32), None, None, 32, 0))
            continue
        attr = {a.name: a.i for a in node.attribute}
        axis, block = attr.get("axis", 1), attr.get("block_size", 0)
        q = array(name).astype(np.int8)
        scale = array(node.input[1]).astype(np.float32)
        if len(node.input) > 2 and node.input[2] and np.any(array(node.input[2]).astype(np.int32)):
            raise SystemExit(f"{path}: {name} has a nonzero zero point; only symmetric weights are handled")
        if block:
            full = np.repeat(scale, block, axis=axis).take(range(q.shape[axis]), axis=axis)
        else:
            full = scale.reshape([-1 if i == axis else 1 for i in range(q.ndim)])
        full = np.broadcast_to(full, q.shape)
        out.append((q * full, q, full, 4 if t.data_type == TensorProto.INT4 else 8, block or 1))
    return out


def layouts(shape):
    """The ways an ONNX weight of this shape can hold engine weights: functions that rearrange an array."""
    yield lambda a: a
    if len(shape) > 1 and 1 in shape:
        yield lambda a: a.reshape(-1)  # Snake's alpha is [1, C, 1] in ONNX
    if len(shape) == 2:
        yield lambda a: a.T  # MatMul's B is [in, out]; the engine's is [out, in]

    def gates(a):  # ONNX LSTM gate order i, o, f, c -> the engine's (torch's) i, f, g, o
        i, o, f, c = np.split(a, 4)
        return np.concatenate([i, f, c, o])

    for d in (0, 1):
        if len(shape) == 3 and shape[0] == 2 and shape[1] % 4 == 0:  # LSTM W and R: [directions, 4H, in]
            yield lambda a, d=d: gates(a[d])
        if len(shape) == 2 and shape[0] == 2 and shape[1] % 8 == 0:  # LSTM B: [directions, Wb(4H) + Rb(4H)]
            yield lambda a, d=d: gates(a[d][: shape[1] // 2])
            yield lambda a, d=d: gates(a[d][shape[1] // 2:])
    if len(shape) == 2 and shape[0] == 2:
        yield lambda a: a[0]  # the token type embedding: the engine keeps type 0


QKV = ("bert_attn.w_qkv", "bert_attn.b_qkv")


def match(reference, sources):
    """{engine name: [(source index, layout), ...]}: for every engine tensor, the ONNX weight nearest in value.

    reference: {name: float32 array} from the safetensors file. The attention's q, k and v are matched one by one."""
    targets = {}
    for name, value in reference.items():
        if name in ("gen_stft.w_real", "gen_stft.w_imag"):  # computed, the same for every precision
            continue
        for i, part in enumerate(np.split(value, 3) if name in QKV else [value]):
            targets[(name, i)] = part
    pairs = {}
    for s, source in enumerate(sources):
        for k, layout in enumerate(layouts(source[0].shape)):
            view = layout(source[0])
            for target, ref in targets.items():
                if view.shape == ref.shape:
                    error = float(np.linalg.norm(view - ref) / max(np.linalg.norm(ref), 1e-9))
                    pairs.setdefault(target, []).append((error, s, k, layout))
    found, taken = {}, set()
    for error, target, s, k, layout in sorted(
            ((e, t, s, k, f) for t, ps in pairs.items() for e, s, k, f in ps), key=lambda p: p[0]):
        if target in found or (s, k) in taken:
            continue
        # int4 rounding leaves a relative error near 0.15; an unrelated tensor is near 1
        if error > 0.4:
            continue
        others = [p for p in pairs[target] if (p[1], p[2]) != (s, k)]
        if others:
            second, s2, _, layout2 = min(others, key=lambda p: p[0])
            if second < 2 * error and not np.array_equal(layout(sources[s][0]), layout2(sources[s2][0])):
                raise SystemExit(f"{target}: two ONNX weights are too alike to tell apart ({error:.4f}, {second:.4f})")
        found[target] = (s, layout, error)
        taken.add((s, k))
    missing = sorted(set(targets) - set(found))
    if missing:
        raise SystemExit(f"no ONNX weight matches {missing[:8]}")
    out = {}
    for (name, i), value in sorted(found.items()):
        out.setdefault(name, []).append(value)
    return out


def compress(scale, block):
    """(axis, block, scale array) that gives back each element's scale: one per `block` steps along `axis`, and one
    for a whole dimension wherever it is constant."""
    best = None
    for axis in range(scale.ndim):
        small = scale.take(range(0, scale.shape[axis], block), axis=axis)
        for d in range(scale.ndim):
            first = small.take([0], axis=d)
            if np.array_equal(np.broadcast_to(first, small.shape), small):
                small = first
        full = small
        if small.shape[axis] > 1:
            full = np.repeat(small, block, axis=axis).take(range(scale.shape[axis]), axis=axis)
        if np.array_equal(np.broadcast_to(full, scale.shape), scale) and (best is None or small.size < best[2].size):
            best = axis, block, np.ascontiguousarray(small)
    if best is None:
        raise SystemExit("scales do not follow a block pattern")
    return best


def pack_int4(q):
    """[rows, ceil(row / 2)] bytes: two values a byte, low nibble first (kt_dequantize, lite/src/utils/gguf.hpp)."""
    rows = q.reshape(q.shape[0], -1).astype(np.uint8) & 15
    if rows.shape[1] % 2:
        rows = np.concatenate([rows, np.zeros((rows.shape[0], 1), np.uint8)], axis=1)
    return (rows[:, 0::2] | (rows[:, 1::2] << 4)).astype(np.uint8)


def quantised_tensors(reference, sources, matched, bits):
    """(tensors to write, "kitten.quant" metadata) for int8 or int4, from the ONNX weights `matched` names."""
    tensors, quant = [], {}
    for name, value in reference.items():
        if name not in matched:
            tensors.append((name, list(value.shape), value.tobytes()))
            continue
        parts = [(sources[s], layout) for s, layout, _ in matched[name]]
        kinds = {(p[0][3], p[0][4]) for p in parts}
        if len(kinds) != 1:  # q, k and v quantised differently
            raise SystemExit(f"{name}: mixed quantisation {kinds}")
        (part_bits, block), = kinds
        if part_bits == 32:
            value = np.ascontiguousarray(np.concatenate([layout(p[0]) for p, layout in parts]), dtype=np.float32)
            tensors.append((name, list(value.shape), value.tobytes()))
            continue
        q = np.ascontiguousarray(np.concatenate([layout(p[1]) for p, layout in parts]))
        scale = np.concatenate([layout(p[2]) for p, layout in parts])
        axis, block, small = compress(scale, block)
        data = pack_int4(q) if part_bits == 4 else q.astype(np.int8)
        # int4's ONNX scales are float16, so float16 holds them exactly
        small = small.astype(np.float16 if bits == 4 else np.float32)
        tensors.append((name, list(data.shape), data.tobytes()))
        tensors.append((name + ".scale", list(small.shape), small.tobytes()))
        quant[name] = {"shape": list(q.shape), "bits": part_bits, "axis": axis, "block": block}
    if not quant or (bits == 4) != any(spec["bits"] == 4 for spec in quant.values()):
        raise SystemExit(f"--onnx is not an int{bits} model")
    return tensors, quant


# ---- files -------------------------------------------------------------------------------------------------------
def bundle(files, out):
    """Data files (name -> bytes) as I8 tensors of one GGUF; the engine reads "<out>.gguf/<name>"."""
    tensors = [(name, [len(data)], data) for name, data in sorted(files.items())]
    write(out, {"general.architecture": "kitten-data"}, tensors)
    print(f"{out.name}: {len(tensors)} files, {out.stat().st_size} bytes")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("files", nargs="+", type=Path, help="config.json safetensors pack out.gguf; --bundle: data out.gguf")
    ap.add_argument("--bundle", action="store_true")
    ap.add_argument("--model", choices=[f"kitten-tts-2-{n}" for n in ("mini", "nano", "pico")])
    ap.add_argument("--precision", choices=("fp32", "int8", "int4"))
    ap.add_argument("--onnx", type=Path)
    ap.add_argument("--int8-onnx", type=Path)
    a = ap.parse_args()
    if a.bundle:
        if len(a.files) != 2:
            ap.error("--bundle takes the data and the output")
        return bundle(pack_files(a.files[0]), a.files[1])
    if (len(a.files) != 4 or not a.model or not a.precision or (a.precision == "fp32") != (a.onnx is None)
            or (a.precision == "int4") != (a.int8_onnx is not None)):
        ap.error("need config.json safetensors pack out.gguf, --model, --precision, --onnx for int8 and int4, "
                 "and --int8-onnx for int4")
    config_path, weights_path, pack_path, out = a.files

    config = json.loads(config_path.read_text(encoding="utf-8"))
    entry = config["models"][weights_path.stem]["architecture"]
    graph = build_arch(entry, f"{weights_path.stem}_{a.precision}")
    reference = extract_weights(load_safetensors(weights_path), entry)
    quant = None
    if a.precision == "fp32":
        tensors = [(name, list(value.shape), value.tobytes()) for name, value in reference.items()]
    else:
        # int4 carries no names, and its float16 values cannot tell the two ALBERT layer norms apart: its weights
        # are the int8 export's, position for position
        named = onnx_tensors(a.int8_onnx or a.onnx)
        matched = match(reference, named)
        sources = onnx_tensors(a.onnx) if a.int8_onnx else named
        if [t[0].shape for t in sources] != [t[0].shape for t in named]:
            raise SystemExit("--onnx and --int8-onnx are not exports of the same model")
        tensors, quant = quantised_tensors(reference, sources, matched, 4 if a.precision == "int4" else 8)
        worst = max(e for parts in matched.values() for _, _, e in parts)
        print(f"{len(quant)} quantised weights; int8 weights within {worst:.3f} of the float32 file")

    files = pack_files(pack_path)
    pack = json.loads(files["kitten.json"])
    pack.update(runtime="kitten_native", model=a.model, precision=a.precision)
    for i in range(len(pack["voices"])):
        raw = files[f"voices/{i}.f32"]
        if len(raw) % 1024:
            raise SystemExit(f"voices/{i}.f32 is not rows of 256 float32 values")
        tensors.append((f"voices.{i}", [len(raw) // 1024, 256], raw))
    kv = {"general.architecture": "kitten-tts", "general.name": a.model,
          "kitten.arch": json.dumps(graph, separators=(",", ":")),
          "kitten.json": json.dumps(pack, ensure_ascii=False), "kitten.vocab": files["vocab.json"].decode()}
    if quant:
        kv["kitten.quant"] = json.dumps(quant, separators=(",", ":"))
    write(out, kv, tensors)
    print(f"{out.name}: {len(tensors)} tensors, {out.stat().st_size} bytes")


if __name__ == "__main__":
    main()
