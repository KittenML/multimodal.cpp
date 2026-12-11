#!/usr/bin/env python3
"""Competitor arm: export Mithi's Kokoro iSTFTNet decoder stage to ONNX for ONNX Runtime (Android CPU).

Same stage boundary as the Multimodal.cpp decoder graph (tools/export_mithi_decoder.py): inputs asr [1,512,T], F0 [1,2T],
N [1,2T], s [1,128], har [1,22,F]; output audio [1, N]. The module below is the publisher's Decoder.forward +
Generator.forward (mithi_tts/kokoro/istftnet.py:313-339, 404-421) with the source (SineGen + torch.stft) passed in
as `har`, weight norm folded by torch's own parametrization, and torch.istft written with ONNX-exportable ops that
keep torch.istft's semantics exactly: one-sided irfft (x2 interior bins, imaginary part of DC/Nyquist ignored),
hann window, overlap-add, divide by the OLA envelope of window^2, center trim. This is how a careful port would
ship Mithi on ONNX Runtime (kokoro-onnx-style), so it is the strongest standard-runtime arm we can build.

Checks (printed): torch module vs the publisher decoder on captured fixtures (SNR), onnxruntime x86 vs torch (SNR).
usage: export_onnx_decoder.py --assets assets/mithi --fixtures DIR --out DIR [--opset 17]
"""
import argparse
import json
import math
import os
import sys

import numpy as np


def snr_db(ref, x):
    n = min(len(ref), len(x))
    e = np.sum((ref[:n].astype(np.float64) - x[:n]) ** 2)
    return float("inf") if e == 0 else float(10 * np.log10(np.sum(ref[:n].astype(np.float64) ** 2) / e))


def build(assets):
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from torch.nn.utils import parametrize
    sys.path.insert(0, assets)
    from safetensors.torch import load_file
    from mithi_tts.tts import KokoroDecoder
    mdir = os.path.join(assets, "model") if os.path.isdir(os.path.join(assets, "model")) else assets
    kcfg = json.load(open(os.path.join(mdir, "kokoro_config.json"), encoding="utf-8"))
    kd = KokoroDecoder(kcfg)
    kd.load_state_dict(load_file(os.path.join(mdir, "decoder.safetensors")))
    kd.eval()
    ref_dec = kd.decoder
    import copy
    dec = copy.deepcopy(ref_dec)
    for mod in dec.modules():
        if parametrize.is_parametrized(mod, "weight"):
            parametrize.remove_parametrizations(mod, "weight", leave_parametrized=True)
    nfft, hop = 20, 5
    win = torch.hann_window(nfft, periodic=True, dtype=torch.float64)
    n = torch.arange(nfft, dtype=torch.float64)
    k = torch.arange(nfft // 2 + 1, dtype=torch.float64)
    ang = 2 * math.pi * k[:, None] * n[None, :] / nfft
    c = torch.full((nfft // 2 + 1, 1), 2.0, dtype=torch.float64)
    c[0] = 1.0
    c[-1] = 1.0
    w_re = (c * torch.cos(ang) * win / nfft).float()[:, None, :]          # [11,1,20]
    w_im = (-c * torch.sin(ang) * win / nfft).float()[:, None, :]
    w_im[0].zero_()
    w_im[-1].zero_()
    w2 = (win ** 2).float()[None, None, :]

    class DecoderStage(nn.Module):
        def __init__(self):
            super().__init__()
            self.d = dec
            self.register_buffer("w_re", w_re)
            self.register_buffer("w_im", w_im)
            self.register_buffer("w2", w2)

        def istft(self, spec, phase):
            re = spec * torch.cos(phase)
            im = spec * torch.sin(phase)
            y = F.conv_transpose1d(re, self.w_re, stride=hop) + F.conv_transpose1d(im, self.w_im, stride=hop)
            env = F.conv_transpose1d(torch.ones_like(spec[:, :1, :]), self.w2, stride=hop)
            y = y / torch.where(env > 1e-11, env, torch.ones_like(env))
            return y[:, 0, nfft // 2: y.shape[-1] - nfft // 2]

        def forward(self, asr, F0_curve, N, s, har):
            d = self.d
            F0 = d.F0_conv(F0_curve.unsqueeze(1))
            Nn = d.N_conv(N.unsqueeze(1))
            x = torch.cat([asr, F0, Nn], 1)
            x = d.encode(x, s)
            asr_res = d.asr_res(asr)
            res = True
            for block in d.decode:
                if res:
                    x = torch.cat([x, asr_res, F0, Nn], 1)
                x = block(x, s)
                if block.upsample_type != "none":
                    res = False
            g = d.generator
            for i in range(g.num_upsamples):
                x = F.leaky_relu(x, negative_slope=0.1)
                xs_ = g.noise_res[i](g.noise_convs[i](har), s)
                x = g.ups[i](x)
                if i == g.num_upsamples - 1:
                    x = g.reflection_pad(x)
                x = x + xs_
                xs = None
                for j in range(g.num_kernels):
                    r = g.resblocks[i * g.num_kernels + j](x, s)
                    xs = r if xs is None else xs + r
                x = xs / g.num_kernels
            x = F.leaky_relu(x)
            x = g.conv_post(x)
            nb = g.post_n_fft // 2 + 1
            return self.istft(torch.exp(x[:, :nb, :]), torch.sin(x[:, nb:, :]))

    return DecoderStage().eval(), ref_dec


def load_fx(d, f):
    T, Fh = f["T"], f["F"]
    asr = np.fromfile(os.path.join(d, f["id"], "asr.f32"), np.float32).reshape(T, 512).T[None].copy()
    f0 = np.fromfile(os.path.join(d, f["id"], "f0.f32"), np.float32)[None]
    nn_ = np.fromfile(os.path.join(d, f["id"], "n.f32"), np.float32)[None]
    s = np.fromfile(os.path.join(d, f["id"], "style.f32"), np.float32)[None]
    har = np.fromfile(os.path.join(d, f["id"], "har.f32"), np.float32).reshape(Fh, 22).T[None].copy()
    ref = np.fromfile(os.path.join(d, f["id"], "ref.f32"), np.float32)
    return asr, f0, nn_, s, har, ref


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--assets", required=True)
    ap.add_argument("--fixtures", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--opset", type=int, default=17)
    a = ap.parse_args()
    import torch
    torch.set_num_threads(4)
    mod, ref_dec = build(a.assets)
    man = json.load(open(os.path.join(a.fixtures, "fixtures.json")))
    fx = man["fixtures"]
    os.makedirs(a.out, exist_ok=True)
    asr, f0, nn_, s, har, ref = load_fx(a.fixtures, fx[0])
    T = lambda x: torch.from_numpy(x)
    path = os.path.join(a.out, "mithi_decoder_stage.onnx")
    with torch.no_grad():
        torch.onnx.export(mod, (T(asr), T(f0), T(nn_), T(s), T(har)), path, opset_version=a.opset, dynamo=False,
                          input_names=["asr", "f0", "n", "style", "har"], output_names=["audio"],
                          dynamic_axes={"asr": {2: "T"}, "f0": {1: "T2"}, "n": {1: "T2"}, "har": {2: "F"},
                                        "audio": {1: "N"}}, do_constant_folding=True)
    import onnx
    import onnxruntime as ort
    mo = onnx.load(path)
    onnx.checker.check_model(mo)
    ops = {}
    for nd in mo.graph.node:
        ops[nd.op_type] = ops.get(nd.op_type, 0) + 1
    so = ort.SessionOptions()
    so.intra_op_num_threads = 4
    sess = ort.InferenceSession(path, so, providers=["CPUExecutionProvider"])
    rep = {"onnx": os.path.basename(path), "bytes": os.path.getsize(path), "opset": a.opset, "ops": ops,
           "ort_x86": ort.__version__, "fixtures": []}
    for f in fx:
        asr, f0, nn_, s, har, ref = load_fx(a.fixtures, f)
        with torch.no_grad():
            yt = mod(T(asr), T(f0), T(nn_), T(s), T(har))[0].numpy()
        yo = sess.run(None, {"asr": asr, "f0": f0, "n": nn_, "style": s, "har": har})[0][0]
        e = {"id": f["id"], "len_ref": int(len(ref)), "len_torch": int(len(yt)), "len_ort": int(len(yo)),
             "snr_torchmod_vs_ref_db": round(snr_db(ref, yt), 2), "snr_ort_vs_ref_db": round(snr_db(ref, yo), 2),
             "max_abs_ort_vs_ref": float(np.max(np.abs(ref[:len(yo)] - yo[:len(ref)])))}
        rep["fixtures"].append(e)
        print(json.dumps(e), flush=True)
    json.dump(rep, open(os.path.join(a.out, "onnx_export_report.json"), "w"), indent=1)
    print(json.dumps({k: v for k, v in rep.items() if k != "fixtures"}))


if __name__ == "__main__":
    main()
