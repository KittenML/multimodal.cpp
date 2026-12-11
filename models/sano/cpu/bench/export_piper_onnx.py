#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only (Sano GPL distribution; competitor-arm tooling, never in the serving path)
"""SANO-23 (CPU lane): KittenML ONNX export of SanoTTS amy in Piper's VITS I/O signature, so ONE graph runs on
plain ONNX Runtime (MLAS CPU EP), sherpa-onnx (vits/piper) and piper-tts.

  inputs : input [1,N] int64 phoneme ids ([BOS,PAD,(id,PAD)...,EOS], Piper framing)
           input_lengths [1] int64 (unused; Piper/sherpa always send it)
           scales [3] float32 = (noise_scale, length_scale, noise_w); only length_scale is used (Sano is noise-free)
  output : output [1,1,S] float32, the tanh output (S = 256 x frames), unclamped

Everything audio.cpp / Multimodal.cpp do on the host is inside the graph (B = 1, no padding, so no masks):
duration features (linspace, log1p length hint, all in float64 then cast as audio.cpp does), the duration stack,
exp/clip/rint (half-to-even)/clip of the durations in float64, the token stack, the length regulator, the frame
features, the frame stack, the decoder (3 x [lrelu 0.1, polyphase-free ConvTranspose1d, 3-branch residual bank]),
lrelu 0.01, post conv, tanh. fp32 compute (X tier). Ids outside a component's vocab map to schwa 59, as both
engines do.

Usage: python -I export_piper_onnx.py --gguf amy-f32.gguf --config config.json --out DIR [--opset 17]
Writes DIR/sano-amy.onnx (+ Piper voice config sano-amy.onnx.json, sherpa-onnx tokens.txt and metadata)."""
import argparse
import json
import math
from pathlib import Path

import numpy as np
import onnx
import torch
import torch.nn.functional as F
from gguf import GGUFReader

SCHWA = 59
BANK_K, BANK_D1, BANK_D2 = (3, 5, 7), (1, 2, 3), (2, 6, 12)


def load_gguf(path):
    r = GGUFReader(path)
    t = {}
    for x in r.tensors:
        dims = [int(d) for d in x.shape]  # ggml ne order (fastest first)
        a = np.array(x.data, dtype=np.float32).reshape(tuple(reversed(dims)))
        t[x.name] = torch.from_numpy(a.copy())
    return t


def lrelu(x, s):
    return torch.where(x > 0.0, x, x * s)


def linspace01(n):
    """audio.cpp/torch.linspace(0,1,n) values: computed in float64, cast to float32 (within 1 ulp of torch)."""
    i = torch.arange(n, dtype=torch.float64)
    den = torch.clamp(n - 1, min=1).to(torch.float64)
    return (i / den).to(torch.float32)


class Conv(torch.nn.Module):
    def __init__(self, w, b, d=1):
        super().__init__()
        if w.dim() == 2:
            w = w[:, :, None]
        self.w = torch.nn.Parameter(w, requires_grad=False)
        self.b = torch.nn.Parameter(b.reshape(-1), requires_grad=False)
        self.d = d
        self.p = d * (w.shape[-1] // 2)

    def forward(self, x):
        return F.conv1d(x, self.w, self.b, padding=self.p, dilation=self.d)


class ResBlock(torch.nn.Module):  # x + scale * conv2(silu(conv1(x)))
    def __init__(self, t, p):
        super().__init__()
        self.c1 = Conv(t[p + ".net.0.weight"], t[p + ".net.0.bias"])
        self.c2 = Conv(t[p + ".net.2.weight"], t[p + ".net.2.bias"])
        self.scale = float(t[p + ".scale"].reshape(-1)[0])

    def forward(self, x):
        u = self.c1(x)
        u = u * torch.sigmoid(u)
        return x + self.c2(u) * self.scale


class Stack(torch.nn.Module):
    def __init__(self, t, emb, proj, blocks, depth, out=None):
        super().__init__()
        self.emb = torch.nn.Parameter(t[emb], requires_grad=False)
        self.vocab = int(t[emb].shape[0])
        self.inp = Conv(t[proj + ".weight"], t[proj + ".bias"])
        self.blocks = torch.nn.ModuleList([ResBlock(t, f"{blocks}{i}") for i in range(depth)])
        self.out = Conv(t[out + ".weight"], t[out + ".bias"]) if out else None

    def forward(self, ids, feats):
        ids = torch.where((ids >= 0) & (ids < self.vocab), ids, torch.full_like(ids, SCHWA))
        x = self.emb[ids].transpose(0, 1).unsqueeze(0)  # [1,H,N]
        x = self.inp(torch.cat([x, feats.unsqueeze(0)], dim=1))
        for b in self.blocks:
            x = b(x)
        return self.out(x) if self.out is not None else x


class Bank(torch.nn.Module):
    def __init__(self, t, prefix):
        super().__init__()
        self.c1 = torch.nn.ModuleList([Conv(t[f"{prefix}.blocks.{b}.conv1.weight"], t[f"{prefix}.blocks.{b}.conv1.bias"], BANK_D1[b]) for b in range(3)])
        self.c2 = torch.nn.ModuleList([Conv(t[f"{prefix}.blocks.{b}.conv2.weight"], t[f"{prefix}.blocks.{b}.conv2.bias"], BANK_D2[b]) for b in range(3)])

    def forward(self, x):
        t = lrelu(x, 0.1)
        acc = None
        for b in range(3):
            y1 = self.c1[b](t) + x
            y2 = self.c2[b](lrelu(y1, 0.1)) + y1
            acc = y2 if acc is None else acc + y2
        return acc / 3.0


class SanoPiper(torch.nn.Module):
    def __init__(self, t, cfg):
        super().__init__()
        d, a = cfg["duration"], cfg["acoustic"]
        self.max_tokens = float(d["max_tokens"])
        self.max_duration = float(d["max_duration"])
        self.dur = Stack(t, "duration.embedding.weight", "duration.input_proj", "duration.blocks.", int(d["depth"]), "duration.output")
        self.tok = Stack(t, "acoustic.embedding.weight", "acoustic.token_input_proj", "acoustic.token_blocks.", int(a["token_depth"]))
        self.fin = Conv(t["acoustic.frame_input_proj.weight"], t["acoustic.frame_input_proj.bias"])
        self.fblocks = torch.nn.ModuleList([ResBlock(t, f"acoustic.frame_blocks.{i}") for i in range(int(a["depth"]))])
        self.lat = Conv(t["acoustic.output.weight"], t["acoustic.output.bias"])
        self.pre = Conv(t["decoder.pre.weight"], t["decoder.pre.bias"])
        self.upw = torch.nn.ParameterList([torch.nn.Parameter(t[f"decoder.up{s}.weight"], requires_grad=False) for s in range(3)])
        self.upb = torch.nn.ParameterList([torch.nn.Parameter(t[f"decoder.up{s}.bias"].reshape(-1), requires_grad=False) for s in range(3)])
        self.banks = torch.nn.ModuleList([Bank(t, f"decoder.res{s}.0") for s in range(3)])
        self.post = Conv(t["decoder.post.weight"], t["decoder.post.bias"])

    def forward(self, input, input_lengths, scales):
        ids = input[0, : input_lengths[0]]  # Piper semantics (keeps input_lengths in the graph)
        n = torch.tensor(ids.shape[0], dtype=torch.int64) if not torch.jit.is_tracing() else torch._shape_as_tensor(ids)[0]
        nd = n.to(torch.float64)
        lin = linspace01(n)
        hint = (torch.log1p(nd) / math.log1p(self.max_tokens)).to(torch.float32)
        dfe = torch.stack([lin, hint.expand_as(lin), torch.ones_like(lin)])
        logd = self.dur(ids, dfe)[0, 0]  # [N] fp32
        scale = scales[1].to(torch.float64)
        d = torch.clamp(torch.exp(logd.to(torch.float64)), min=1.0)
        d = torch.round(d * scale)  # half-to-even = std::rint
        d = torch.clamp(d, 1.0, self.max_duration)
        di = d.to(torch.int64)
        dmax = torch.clamp(torch.max(d), min=1.0)
        tfe = torch.stack([lin, (torch.log1p(d) / torch.log1p(dmax)).to(torch.float32)])
        ctx = self.tok(ids, tfe)[0]  # [H,N]
        ends = torch.cumsum(di, 0)
        nf = ends[-1]
        pos = torch.arange(nf, dtype=torch.int64)
        tok = (pos.unsqueeze(1) >= ends.unsqueeze(0)).to(torch.int64).sum(1)  # frame -> token
        e = ctx.index_select(1, tok)  # [H,F]
        starts = ends - di
        j = (pos - starts.index_select(0, tok)).to(torch.float64)
        dk = di.index_select(0, tok)
        r2 = torch.where(dk == 1, torch.zeros_like(j), j / torch.clamp(dk - 1, min=1).to(torch.float64))
        r1 = tok.to(torch.float64) / torch.clamp(n - 1, min=1).to(torch.float64)
        ffe = torch.stack([linspace01(nf), r1.to(torch.float32), r2.to(torch.float32)])
        y = self.fin(torch.cat([e, ffe]).unsqueeze(0))
        for b in self.fblocks:
            y = b(y)
        y = self.pre(self.lat(y))
        for s, (st, pd) in enumerate(((8, 4), (8, 4), (4, 2))):
            y = F.conv_transpose1d(lrelu(y, 0.1), self.upw[s], self.upb[s], stride=st, padding=pd)
            y = self.banks[s](y)
        y = torch.tanh(self.post(lrelu(y, 0.01)))
        return y  # [1,1,S]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--gguf", required=True)
    ap.add_argument("--config", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--opset", type=int, default=17)
    ap.add_argument("--check-ids", help="file with one id list per line: compare torch eager vs ORT")
    a = ap.parse_args()
    cfg = json.loads(Path(a.config).read_text())
    t = load_gguf(a.gguf)
    m = SanoPiper(t, cfg).eval()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    path = out / "sano-amy.onnx"
    ex_ids = torch.tensor([[1, 0, 20, 0, 31, 0, 2]], dtype=torch.int64)
    ls = float(np.float32(cfg["duration_length_scale"]))
    ex = (ex_ids, torch.tensor([7], dtype=torch.int64), torch.tensor([0.667, ls, 0.8], dtype=torch.float32))
    with torch.no_grad():
        torch.onnx.export(m, ex, str(path), opset_version=a.opset, dynamo=False,
                          input_names=["input", "input_lengths", "scales"], output_names=["output"],
                          dynamic_axes={"input": {1: "phonemes"}, "output": {2: "samples"}})
    model = onnx.load(str(path))
    meta = {"model_type": "vits", "comment": "piper", "language": "English", "voice": cfg.get("espeak_voice", "en-us"),
            "has_espeak": "1", "n_speakers": "1", "sample_rate": str(int(cfg["sample_rate"])), "add_blank": "0",
            "noise_scale": "0.667", "length_scale": repr(ls), "noise_scale_w": "0.8",
            "punctuation": "; : , . ! ? ¡ ¿ — … \" « » “ ”", "kittenml": "Sano amy (piperlite) KittenML export, Piper I/O"}
    for k, v in meta.items():
        p = model.metadata_props.add()
        p.key, p.value = k, v
    onnx.save(model, str(path))
    idmap = cfg["phoneme_id_map"]
    with open(out / "tokens.txt", "w", encoding="utf-8") as f:
        for sym, ids in idmap.items():
            f.write(f"{sym} {ids[0] if isinstance(ids, list) else ids}\n")
    piper_cfg = {"audio": {"sample_rate": int(cfg["sample_rate"]), "quality": "medium"},
                 "espeak": {"voice": cfg.get("espeak_voice", "en-us")}, "language": {"code": "en_US"},
                 "inference": {"noise_scale": 0.667, "length_scale": ls, "noise_w": 0.8},
                 "phoneme_type": "espeak", "phoneme_map": {}, "phoneme_id_map": {k: (v if isinstance(v, list) else [v]) for k, v in idmap.items()},
                 "num_symbols": max(max(v) if isinstance(v, list) else v for v in idmap.values()) + 1, "num_speakers": 1,
                 "speaker_id_map": {}, "piper_version": "1.0.0", "dataset": "sano-amy (KittenML export)"}
    (out / "sano-amy.onnx.json").write_text(json.dumps(piper_cfg, ensure_ascii=False, indent=1))
    rep = {"onnx": str(path), "opset": a.opset, "torch": torch.__version__, "length_scale": ls}
    if a.check_ids:
        import onnxruntime as ort
        so = ort.SessionOptions()
        so.intra_op_num_threads = 4
        s = ort.InferenceSession(str(path), so, providers=["CPUExecutionProvider"])
        worst = 0.0
        n = 0
        for line in Path(a.check_ids).read_text().splitlines():
            if not line.strip():
                continue
            ids = torch.tensor([[int(v) for v in line.split()]], dtype=torch.int64)
            with torch.no_grad():
                ref = m(ids, torch.tensor([ids.shape[1]]), ex[2]).numpy()
            got = s.run(None, {"input": ids.numpy(), "input_lengths": np.array([ids.shape[1]], np.int64), "scales": ex[2].numpy()})[0]
            if got.shape != ref.shape:
                rep.setdefault("shape_mismatch", []).append([list(got.shape), list(ref.shape)])
                continue
            worst = max(worst, float(np.max(np.abs(got - ref))))
            n += 1
        rep["torch_vs_ort"] = {"fixtures": n, "max_abs": worst}
    (out / "export-report.json").write_text(json.dumps(rep, indent=1) + "\n")
    print(json.dumps(rep))


if __name__ == "__main__":
    main()
