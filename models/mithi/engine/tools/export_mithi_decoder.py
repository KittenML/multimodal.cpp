#!/usr/bin/env python3
"""Export Mithi's Kokoro iSTFTNet decoder (decoder blocks + generator) for the native tts08 CPU interpreter.

Writes <out>/mithi_decoder_fp32_arch.json and <out>/mithi_decoder_fp32.bin (W1X1). The graph is the Kokoro-82M
decoder that Mithi uses (mithi_tts/kokoro/istftnet.py: Decoder + Generator): the same node types and weight names as
KittenTTS 0.8 80M (tools/kitten/gen_arch_kitten.py in cpp-nn-inference), with Mithi's 3 resblocks per stage
(kernels 3/7/11) instead of Kitten's 2.

Graph inputs (time-major rows, channels contiguous):
  asr        [T, 512]   text-encoder output aligned to frames (reference: text_encoder(...) @ aln)
  f0         [2T, 1]    F0 curve (Hz) after decode() and the pitch shift
  n          [2T, 1]    energy curve
  style_dec  [128]      voice pack row [:128]
  har        [F, 22]    STFT magnitude|phase of the harmonic source (computed by the caller with the reference's
                         torch SineGen + l_linear + tanh + torch.stft, so the RNG stream and the source are exact)
Output: t_audio [N] (24 kHz).

Weights: weight_norm is folded with torch's own parametrization (module.weight evaluates torch._weight_norm, the
same op the reference runs on every forward), so the folded fp32 weights equal the reference's effective weights.

usage: export_mithi_decoder.py --assets assets/mithi --out path/to/native
"""
import argparse
import io
import json
import locale
import math
import os
import struct
import sys

import numpy as np

STYLE = 128
UPS_RATES = [10, 6]
UPS_KERNELS = [20, 12]
RB_KERNELS = [3, 7, 11]
RB_DIL = [1, 3, 5]
NOISE_KERNELS = [7, 11]
NFFT, HOP = 20, 5


# ---------------------------------------------------------------- graph
def nd(name, op, inputs, outputs, **kw):
    n = {"name": name, "op": op, "inputs": inputs if isinstance(inputs, list) else [inputs],
         "outputs": outputs if isinstance(outputs, list) else [outputs]}
    n.update(kw)
    return n


def ada_in1d(name, inp, out, C):
    return nd(name, "ada_in1d_fp32", [inp, "style_dec"], [out], C=C, C_style=STYLE)


def adain_resblk1d(pfx, dim_in, dim_out, upsample, x_in):
    n = [ada_in1d(f"{pfx}_n1", x_in, f"{pfx}_n1t", dim_in),
         nd(f"{pfx}_r1", "leaky_relu_fp32", [f"{pfx}_n1t"], [f"{pfx}_r1t"], alpha=0.2)]
    c1_in = f"{pfx}_r1t"
    if upsample:
        n.append(nd(f"{pfx}_pool", "conv_transpose1d_fp32", [c1_in], [f"{pfx}_pooled"], C_in=dim_in, C_out=dim_in,
                    kernel_size=3, stride=2, padding=1, output_padding=1, groups=dim_in))
        c1_in = f"{pfx}_pooled"
    n += [nd(f"{pfx}_c1", "conv1d_fp32", [c1_in], [f"{pfx}_c1t"], C_in=dim_in, C_out=dim_out, kernel_size=3,
             stride=1, padding=1),
          ada_in1d(f"{pfx}_n2", f"{pfx}_c1t", f"{pfx}_n2t", dim_out),
          nd(f"{pfx}_r2", "leaky_relu_fp32", [f"{pfx}_n2t"], [f"{pfx}_r2t"], alpha=0.2),
          nd(f"{pfx}_c2", "conv1d_fp32", [f"{pfx}_r2t"], [f"{pfx}_c2t"], C_in=dim_out, C_out=dim_out,
             kernel_size=3, stride=1, padding=1)]
    sc = x_in
    if upsample:
        n.append(nd(f"{pfx}_sc_up", "upsample_nearest1d_fp32", [x_in], [f"{pfx}_sc_up_t"], scale_factor=2))
        sc = f"{pfx}_sc_up_t"
    if dim_in != dim_out:
        n.append(nd(f"{pfx}_sc", "conv1d_fp32", [sc], [f"{pfx}_sc_t"], C_in=dim_in, C_out=dim_out, kernel_size=1,
                    stride=1, padding=0))
        sc = f"{pfx}_sc_t"
    n += [nd(f"{pfx}_add", "add_fp32", [f"{pfx}_c2t", sc], [f"{pfx}_addt"]),
          nd(f"{pfx}_sc2", "scale_fp32", [f"{pfx}_addt"], [f"{pfx}_out"], scalar=1.0 / math.sqrt(2))]
    return n, f"{pfx}_out"


def adain_resblk1_gen(pfx, ch, k, x_in):
    n, cur = [], x_in
    for di, dil in enumerate(RB_DIL):
        ip = f"{pfx}_d{di}"
        n += [ada_in1d(f"{ip}_n1", cur, f"{ip}_n1t", ch),
              nd(f"{ip}_sk1", "snake1d_fp32", [f"{ip}_n1t"], [f"{ip}_sk1t"]),
              nd(f"{ip}_c1", "conv1d_fp32", [f"{ip}_sk1t"], [f"{ip}_c1t"], C_in=ch, C_out=ch, kernel_size=k, stride=1,
                 padding=(k * dil - dil) // 2, dilation=dil),
              ada_in1d(f"{ip}_n2", f"{ip}_c1t", f"{ip}_n2t", ch),
              nd(f"{ip}_sk2", "snake1d_fp32", [f"{ip}_n2t"], [f"{ip}_sk2t"]),
              nd(f"{ip}_c2", "conv1d_fp32", [f"{ip}_sk2t"], [f"{ip}_c2t"], C_in=ch, C_out=ch, kernel_size=k, stride=1,
                 padding=(k - 1) // 2, dilation=1),
              nd(f"{ip}_add", "add_fp32", [f"{ip}_c2t", cur], [f"{ip}_out"])]
        cur = f"{ip}_out"
    return n, cur


def build_arch(hidden=512, enc_ch=1024, dec_hidden=1024, ups_init=512):
    nodes = [nd("dec_f0_conv", "conv1d_fp32", ["f0"], ["t_f0d"], C_in=1, C_out=1, kernel_size=3, stride=2, padding=1),
             nd("dec_n_conv", "conv1d_fp32", ["n"], ["t_nd"], C_in=1, C_out=1, kernel_size=3, stride=2, padding=1),
             nd("dec_cat_01", "concat1d_fp32", ["asr", "t_f0d"], ["t_dec_cat01"], C2=1),
             nd("dec_cat_012", "concat1d_fp32", ["t_dec_cat01", "t_nd"], ["t_dec_in"], C2=1),
             nd("asr_res", "conv1d_fp32", ["asr"], ["t_asr_res"], C_in=hidden, C_out=64, kernel_size=1, stride=1,
                padding=0),
             nd("dec_ctx01", "concat1d_fp32", ["t_asr_res", "t_f0d"], ["t_dec_ctx01"], C2=1),
             nd("dec_ctx012", "concat1d_fp32", ["t_dec_ctx01", "t_nd"], ["t_dec_ctx"], C2=1)]
    b, cur = adain_resblk1d("enc", hidden + 2, enc_ch, False, "t_dec_in")
    nodes += b
    for di in range(4):
        nodes.append(nd(f"dec{di}_cat", "concat1d_fp32", [cur, "t_dec_ctx"], [f"t_dec{di}_in"], C2=66))
        b, cur = adain_resblk1d(f"dec{di}", (enc_ch if di == 0 else dec_hidden) + 66,
                                ups_init if di == 3 else dec_hidden, di == 3, f"t_dec{di}_in")
        nodes += b
    for i in range(len(UPS_RATES)):
        ch_in, ch_out = ups_init // 2 ** i, ups_init // 2 ** (i + 1)
        nodes.append(nd(f"gen_lr{i}", "leaky_relu_fp32", [cur], [f"t_gen_lr{i}"], alpha=0.1))
        last = i + 1 == len(UPS_RATES)
        nc_k = 1 if last else UPS_RATES[i + 1] * 2
        nc_s = 1 if last else UPS_RATES[i + 1]
        nc_p = 0 if last else (nc_s + 1) // 2
        nodes.append(nd(f"gen_nc{i}", "conv1d_fp32", ["har"], [f"t_gen_nc{i}"], C_in=NFFT + 2, C_out=ch_out,
                        kernel_size=nc_k, stride=nc_s, padding=nc_p))
        b, nr = adain_resblk1_gen(f"gen_nr{i}", ch_out, NOISE_KERNELS[i], f"t_gen_nc{i}")
        nodes += b
        uk, us = UPS_KERNELS[i], UPS_RATES[i]
        nodes.append(nd(f"gen_up{i}", "conv_transpose1d_fp32", [f"t_gen_lr{i}"], [f"t_gen_up{i}"], C_in=ch_in,
                        C_out=ch_out, kernel_size=uk, stride=us, padding=(uk - us) // 2))
        ups = f"t_gen_up{i}"
        if last:
            nodes.append(nd(f"gen_pad{i}", "reflection_pad1d_fp32", [ups], [f"t_gen_pad{i}"]))
            ups = f"t_gen_pad{i}"
        nodes.append(nd(f"gen_add_n{i}", "add_fp32", [ups, nr], [f"t_gen_xn{i}"]))
        outs = []
        for j, k in enumerate(RB_KERNELS):
            b, o = adain_resblk1_gen(f"gen_rb{i}_{j}", ch_out, k, f"t_gen_xn{i}")
            nodes += b
            outs.append(o)
        nodes.append(nd(f"gen_rb{i}_s01", "add_fp32", [outs[0], outs[1]], [f"t_gen_rb{i}_s01"]))
        nodes.append(nd(f"gen_rb{i}_s012", "add_fp32", [f"t_gen_rb{i}_s01", outs[2]], [f"t_gen_rb{i}_s"]))
        nodes.append(nd(f"gen_rb{i}_avg", "scale_fp32", [f"t_gen_rb{i}_s"], [f"t_gen_rb{i}"],
                        scalar=1.0 / len(RB_KERNELS)))
        cur = f"t_gen_rb{i}"
    final_ch = ups_init // 2 ** len(UPS_RATES)
    nb = NFFT // 2 + 1
    nodes += [nd("gen_final_lr", "leaky_relu_fp32", [cur], ["t_gen_flr"], alpha=0.01),
              nd("gen_post", "conv1d_fp32", ["t_gen_flr"], ["t_gen_post"], C_in=final_ch, C_out=NFFT + 2,
                 kernel_size=7, stride=1, padding=3),
              nd("gen_slice_mag", "slice_channels_fp32", ["t_gen_post"], ["t_gen_mag"], ch_start=0, ch_end=nb),
              nd("gen_slice_phase", "slice_channels_fp32", ["t_gen_post"], ["t_gen_phase"], ch_start=nb, ch_end=2 * nb),
              nd("gen_exp", "exp_fp32", ["t_gen_mag"], ["t_spec"]),
              nd("gen_sin", "sin_fp32", ["t_gen_phase"], ["t_phase"]),
              nd("gen_istft", "istft_fp32", ["t_spec", "t_phase"], ["t_audio"], n_fft=NFFT, hop_size=HOP,
                 normalized=True)]   # torch.istft semantics: x2 interior bins, divide by OLA(win^2)
    return {"model": "mithi_decoder_fp32",
            "inputs": [{"name": "asr", "shape": [1, 0, 1, hidden], "dtype": "float32"},
                       {"name": "f0", "shape": [1, 0, 1, 1], "dtype": "float32"},
                       {"name": "n", "shape": [1, 0, 1, 1], "dtype": "float32"},
                       {"name": "style_dec", "shape": [1, 1, 1, STYLE], "dtype": "float32"},
                       {"name": "har", "shape": [1, 0, 1, NFFT + 2], "dtype": "float32"}],
            "outputs": [{"name": "t_audio"}], "nodes": nodes}


# ---------------------------------------------------------------- weights (W1X1)
class W1X1:
    def __init__(self):
        self.t = {}

    def add(self, name, arr):
        arr = np.ascontiguousarray(np.asarray(arr, dtype=np.float32))
        assert len(name) <= 63 and name not in self.t, name
        self.t[name] = struct.pack("BBH" + "i" * arr.ndim, 1, 0, arr.ndim, *arr.shape) + arr.tobytes()

    def write(self, path):
        n = len(self.t)
        base = 12 + n * 80
        idx, dat, off = io.BytesIO(), io.BytesIO(), base
        for nm, blob in self.t.items():
            idx.write(nm.encode("ascii").ljust(64, b"\0"))
            idx.write(struct.pack("<QII", off, len(blob), 0))
            dat.write(blob)
            off += len(blob)
        with open(path, "wb") as f:
            f.write(b"W1X1")
            f.write(struct.pack("<II", 1, n))
            f.write(idx.getvalue())
            f.write(dat.getvalue())


def export_weights(dec, w):
    """dec: mithi_tts KokoroDecoder().decoder (istftnet.Decoder), eval, fp32, parametrizations live."""
    import torch

    def T(x):
        return x.detach().float().cpu().numpy()

    def conv(node, m):
        w.add(f"{node}.weight", T(m.weight))         # parametrized: evaluates torch._weight_norm like the reference
        if m.bias is not None:
            w.add(f"{node}.bias", T(m.bias))

    def adain(node, m):
        w.add(f"{node}.fc.weight", T(m.fc.weight))
        w.add(f"{node}.fc.bias", T(m.fc.bias))
        if m.norm.weight is not None and not torch.all(m.norm.weight == 1):
            w.add(f"{node}.norm.weight", T(m.norm.weight))
        if m.norm.bias is not None and not torch.all(m.norm.bias == 0):
            w.add(f"{node}.norm.bias", T(m.norm.bias))

    def blk(pfx, m):
        adain(f"{pfx}_n1", m.norm1)
        if m.upsample_type != "none":
            conv(f"{pfx}_pool", m.pool)
        conv(f"{pfx}_c1", m.conv1)
        adain(f"{pfx}_n2", m.norm2)
        conv(f"{pfx}_c2", m.conv2)
        if m.learned_sc:
            conv(f"{pfx}_sc", m.conv1x1)

    def gblk(pfx, m):
        for di in range(3):
            ip = f"{pfx}_d{di}"
            adain(f"{ip}_n1", m.adain1[di])
            w.add(f"{ip}_sk1.alpha", T(m.alpha1[di]).flatten())
            conv(f"{ip}_c1", m.convs1[di])
            adain(f"{ip}_n2", m.adain2[di])
            w.add(f"{ip}_sk2.alpha", T(m.alpha2[di]).flatten())
            conv(f"{ip}_c2", m.convs2[di])

    with torch.no_grad():
        conv("dec_f0_conv", dec.F0_conv)
        conv("dec_n_conv", dec.N_conv)
        conv("asr_res", dec.asr_res[0])
        blk("enc", dec.encode)
        for di in range(4):
            blk(f"dec{di}", dec.decode[di])
        g = dec.generator
        nk = g.num_kernels
        for i in range(len(g.ups)):
            conv(f"gen_nc{i}", g.noise_convs[i])
            gblk(f"gen_nr{i}", g.noise_res[i])
            conv(f"gen_up{i}", g.ups[i])
            for j in range(nk):
                gblk(f"gen_rb{i}_{j}", g.resblocks[i * nk + j])
        conv("gen_post", g.conv_post)


def main():
    if sys.platform == "win32":
        locale.setlocale(locale.LC_CTYPE, ".UTF8")  # sentencepiece opens narrow paths, as under C:\\Users\\jörg
    ap = argparse.ArgumentParser()
    ap.add_argument("--assets", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    import torch
    sys.path.insert(0, a.assets)
    from safetensors.torch import load_file
    from mithi_tts.tts import KokoroDecoder
    m = os.path.join(a.assets, "model") if os.path.isdir(os.path.join(a.assets, "model")) else a.assets
    kcfg = json.load(open(os.path.join(m, "kokoro_config.json"), encoding="utf-8"))
    kd = KokoroDecoder(kcfg)
    kd.load_state_dict(load_file(os.path.join(m, "decoder.safetensors")))
    kd.eval()
    assert kcfg["istftnet"]["resblock_kernel_sizes"] == RB_KERNELS
    os.makedirs(a.out, exist_ok=True)
    arch = build_arch(hidden=kcfg["hidden_dim"])
    with open(os.path.join(a.out, "mithi_decoder_fp32_arch.json"), "w") as f:
        json.dump(arch, f, indent=1)
    w = W1X1()
    export_weights(kd.decoder, w)
    w.write(os.path.join(a.out, "mithi_decoder_fp32.bin"))
    ops = {}
    for n in arch["nodes"]:
        ops[n["op"]] = ops.get(n["op"], 0) + 1
    print(json.dumps({"nodes": len(arch["nodes"]), "tensors": len(w.t), "ops": ops}))


if __name__ == "__main__":
    main()
