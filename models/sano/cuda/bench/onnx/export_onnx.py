#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only (Multimodal.cpp GPL build; Sano bench tooling)
"""SANO-23: KittenML ONNX export of SanoTTS amy for the generic-runtime competitor arms
(ONNX Runtime CUDA EP and TensorRT FP32). Not part of the Multimodal.cpp serving path.

The graphs are a PyTorch re-statement of the pinned numpy reference (sanotts c1fc3589, models.py), batched with
explicit length masks so that a request padded inside a batch sees the same zero padding as when it runs alone
("masked variant" in plan SANO-23). G2P and duration rounding stay on the host, as in Multimodal.cpp.

  sano_duration.onnx   ids[B,N] i64, feats[B,3,N] f32, mask[B,1,N] f32            -> log_dur[B,N]
  sano_acoustic.onnx   ids[B,N] i64, tok_feats[B,2,N], tok_mask[B,1,N],
                       frame_tok[B,F] i64, frame_feats[B,3,F], frame_mask[B,1,F]  -> audio[B,F*256] (tanh output)

Usage (host, torch env):
  python export_onnx.py --pack path/to/amy --out DIR [--verify GOLDEN_DIR] [--opset 17]
--verify renders every golden fixture (ids, durations from <id>.ids/.dur) with torch fp32 on CPU, batched (all
fixtures padded into one batch) and alone, and reports PCM16 agreement with the numpy reference.
"""
import argparse
import json
import math
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

HOP = 256


def load_pack(d):
    d = Path(d)
    blob = (d / "weights.fp16.bin").read_bytes()
    t = {}
    for line in (d / "index.tsv").read_text().splitlines():
        if not line.strip():
            continue
        name, ndim, shape, off, nb = line.split("\t")
        shape = [int(s) for s in shape.split(",")] if shape else []
        arr = np.frombuffer(blob, dtype="<f2", count=int(nb) // 2, offset=int(off)).astype(np.float32).reshape(shape)
        t[name] = torch.from_numpy(arr.copy())
    cfg = dict(l.split("\t", 1) for l in (d / "config.tsv").read_text().splitlines() if l.strip())
    return t, cfg


class Conv(torch.nn.Module):
    def __init__(self, w, b, dilation=1):
        super().__init__()
        if w.dim() == 2:
            w = w[:, :, None]
        self.w = torch.nn.Parameter(w, requires_grad=False)
        self.b = torch.nn.Parameter(b, requires_grad=False)
        self.d = dilation
        self.pad = dilation * (w.shape[-1] // 2)

    def forward(self, x):
        return F.conv1d(x, self.w, self.b, padding=self.pad, dilation=self.d)


class ResBlock(torch.nn.Module):
    """x + scale * conv2(silu(conv1(x))), inputs of every k>1 conv masked."""

    def __init__(self, t, p):
        super().__init__()
        self.c1 = Conv(t[p + ".net.0.weight"], t[p + ".net.0.bias"])
        self.c2 = Conv(t[p + ".net.2.weight"], t[p + ".net.2.bias"])
        self.scale = float(t[p + ".scale"].reshape(-1)[0])

    def forward(self, x, m):
        u = self.c1(x * m)
        u = u / (1.0 + torch.exp(-u))      # numpy silu: x / (1 + exp(-x))
        u = self.c2(u * m)
        return x + self.scale * u


def lrelu(x, s):
    return torch.where(x > 0.0, x, s * x)


class Duration(torch.nn.Module):
    def __init__(self, t, depth):
        super().__init__()
        self.emb = torch.nn.Parameter(t["duration.embedding.weight"], requires_grad=False)
        self.inp = Conv(t["duration.input_proj.weight"], t["duration.input_proj.bias"])
        self.blocks = torch.nn.ModuleList([ResBlock(t, f"duration.blocks.{i}") for i in range(depth)])
        self.out = Conv(t["duration.output.weight"], t["duration.output.bias"])

    def forward(self, ids, feats, mask):
        x = self.emb[ids].transpose(1, 2)                      # [B,64,N]
        x = self.inp(torch.cat([x, feats], dim=1))
        for b in self.blocks:
            x = b(x, mask)
        return self.out(x)[:, 0, :]                            # [B,N]


class Bank(torch.nn.Module):
    K, D1, D2 = (3, 5, 7), (1, 2, 3), (2, 6, 12)

    def __init__(self, t, prefix):
        super().__init__()
        self.c1 = torch.nn.ModuleList()
        self.c2 = torch.nn.ModuleList()
        for b in range(3):
            p = f"{prefix}.blocks.{b}"
            self.c1.append(Conv(t[p + ".conv1.weight"], t[p + ".conv1.bias"], self.D1[b]))
            self.c2.append(Conv(t[p + ".conv2.weight"], t[p + ".conv2.bias"], self.D2[b]))

    def forward(self, x, m):
        x = x * m
        t = lrelu(x, 0.1)
        acc = None
        for b in range(3):
            y1 = self.c1[b](t) + x
            y2 = self.c2[b](lrelu(y1 * m, 0.1)) + y1
            acc = y2 if acc is None else acc + y2
        return acc / 3.0


class Acoustic(torch.nn.Module):
    def __init__(self, t, token_depth, depth):
        super().__init__()
        self.emb = torch.nn.Parameter(t["acoustic.embedding.weight"], requires_grad=False)
        self.tin = Conv(t["acoustic.token_input_proj.weight"], t["acoustic.token_input_proj.bias"])
        self.tblocks = torch.nn.ModuleList([ResBlock(t, f"acoustic.token_blocks.{i}") for i in range(token_depth)])
        self.fin = Conv(t["acoustic.frame_input_proj.weight"], t["acoustic.frame_input_proj.bias"])
        self.fblocks = torch.nn.ModuleList([ResBlock(t, f"acoustic.frame_blocks.{i}") for i in range(depth)])
        self.lat = Conv(t["acoustic.output.weight"], t["acoustic.output.bias"])
        self.pre = Conv(t["decoder.pre.weight"], t["decoder.pre.bias"])
        self.ups = torch.nn.ParameterList()
        self.upb = torch.nn.ParameterList()
        for s in range(3):
            self.ups.append(torch.nn.Parameter(t[f"decoder.up{s}.weight"], requires_grad=False))
            self.upb.append(torch.nn.Parameter(t[f"decoder.up{s}.bias"], requires_grad=False))
        self.banks = torch.nn.ModuleList([Bank(t, f"decoder.res{s}.0") for s in range(3)])
        self.post = Conv(t["decoder.post.weight"], t["decoder.post.bias"])

    @staticmethod
    def up_mask(m, r):
        b, _, f = m.shape
        return m.unsqueeze(-1).expand(b, 1, f, r).reshape(b, 1, f * r)

    def forward(self, ids, tok_feats, tok_mask, frame_tok, frame_feats, frame_mask):
        x = self.emb[ids].transpose(1, 2)                      # [B,64,N]
        x = self.tin(torch.cat([x, tok_feats], dim=1))
        for b in self.tblocks:
            x = b(x, tok_mask)
        idx = frame_tok.unsqueeze(1).expand(-1, x.shape[1], -1)
        e = torch.gather(x, 2, idx)                            # [B,64,F] length regulator
        y = self.fin(torch.cat([e, frame_feats], dim=1))
        for b in self.fblocks:
            y = b(y, frame_mask)
        y = self.lat(y)                                        # latent [B,192,F]
        m = frame_mask
        y = self.pre(y * m)
        strides, pads = (8, 8, 4), (4, 4, 2)
        for s in range(3):
            y = lrelu(y * m, 0.1)
            y = F.conv_transpose1d(y, self.ups[s], self.upb[s], stride=strides[s], padding=pads[s])
            m = self.up_mask(m, strides[s])
            y = self.banks[s](y, m)
        y = lrelu(y * m, 0.01)
        y = torch.tanh(self.post(y))
        return y[:, 0, :]                                      # [B,F*256]


# ---------------- host side (numpy semantics of the reference) ----------------

def linspace01(n):
    if n <= 1:
        return np.zeros((max(n, 0),), dtype=np.float32)
    return np.linspace(0.0, 1.0, n, dtype=np.float64).astype(np.float32)


def duration_inputs(ids_list, max_tokens):
    B, N = len(ids_list), max(len(i) for i in ids_list)
    ids = np.zeros((B, N), np.int64)
    feats = np.zeros((B, 3, N), np.float32)
    mask = np.zeros((B, 1, N), np.float32)
    for b, i in enumerate(ids_list):
        n = len(i)
        ids[b, :n] = i
        feats[b, 0, :n] = linspace01(n)
        feats[b, 1, :n] = np.float32(np.log1p(np.float64(n)) / np.log1p(np.float64(max_tokens)))
        feats[b, 2, :n] = 1.0
        mask[b, 0, :n] = 1.0
    return ids, feats, mask


def round_durations(log_dur, length_scale, max_duration):
    d = np.exp(log_dur.astype(np.float32))
    d = np.clip(d, 1.0, None)
    d = np.round(d * float(length_scale))
    d = np.clip(d, 1.0, float(max_duration))
    return d.astype(np.int64)


def acoustic_inputs(ids_list, dur_list):
    B = len(ids_list)
    N = max(len(i) for i in ids_list)
    Fm = max(int(np.sum(d)) for d in dur_list)
    ids = np.zeros((B, N), np.int64)
    tf = np.zeros((B, 2, N), np.float32)
    tm = np.zeros((B, 1, N), np.float32)
    ft = np.zeros((B, Fm), np.int64)
    ff = np.zeros((B, 3, Fm), np.float32)
    fm = np.zeros((B, 1, Fm), np.float32)
    for b, (i, d) in enumerate(zip(ids_list, dur_list)):
        n, d = len(i), np.asarray(d, np.int64)
        f = int(d.sum())
        ids[b, :n] = i
        tf[b, 0, :n] = linspace01(n)
        df = d.astype(np.float64)
        tf[b, 1, :n] = (np.log1p(df) / np.log1p(max(float(df.max()), 1.0))).astype(np.float32)
        tm[b, 0, :n] = 1.0
        ft[b, :f] = np.repeat(np.arange(n), d)
        ff[b, 0, :f] = linspace01(f)
        tc = max(n - 1, 1)
        pos = 0
        for k in range(n):
            dk = int(d[k])
            ff[b, 1, pos:pos + dk] = np.float32(float(k) / float(tc))
            ff[b, 2, pos:pos + dk] = 0.0 if dk == 1 else (np.arange(dk, dtype=np.float64) / np.float64(dk - 1)).astype(np.float32)
            pos += dk
        fm[b, 0, :f] = 1.0
    return ids, tf, tm, ft, ff, fm


def pcm16(x):
    return np.clip(np.rint(np.asarray(x, dtype=np.float64) * 32768.0), -32768, 32767).astype("<i2")


def build(pack):
    t, cfg = load_pack(pack)
    dur = Duration(t, int(cfg["duration_depth"])).eval()
    ac = Acoustic(t, int(cfg["acoustic_token_depth"]), int(cfg["acoustic_depth"])).eval()
    return dur, ac, cfg


def export(dur, ac, out, opset):
    out.mkdir(parents=True, exist_ok=True)
    ids, feats, mask = duration_inputs([[1, 5, 9, 3], [2, 7]], 265)
    a = [torch.from_numpy(v) for v in (ids, feats, mask)]
    torch.onnx.export(dur, tuple(a), str(out / "sano_duration.onnx"), opset_version=opset, dynamo=False,
                      input_names=["ids", "feats", "mask"], output_names=["log_dur"],
                      dynamic_axes={"ids": {0: "B", 1: "N"}, "feats": {0: "B", 2: "N"}, "mask": {0: "B", 2: "N"},
                                    "log_dur": {0: "B", 1: "N"}})
    acin = acoustic_inputs([[1, 5, 9, 3], [2, 7]], [[2, 3, 1, 4], [5, 2]])
    a = [torch.from_numpy(v) for v in acin]
    names = ["ids", "tok_feats", "tok_mask", "frame_tok", "frame_feats", "frame_mask"]
    dyn = {"ids": {0: "B", 1: "N"}, "tok_feats": {0: "B", 2: "N"}, "tok_mask": {0: "B", 2: "N"},
           "frame_tok": {0: "B", 1: "F"}, "frame_feats": {0: "B", 2: "F"}, "frame_mask": {0: "B", 2: "F"},
           "audio": {0: "B", 1: "S"}}
    torch.onnx.export(ac, tuple(a), str(out / "sano_acoustic.onnx"), opset_version=opset, dynamo=False,
                      input_names=names, output_names=["audio"], dynamic_axes=dyn)


@torch.no_grad()
def render(dur, ac, cfg, ids_list, dur_list=None):
    """Batched render: returns (durations, pcm16 list). dur_list given -> skip the duration model."""
    if dur_list is None:
        i, f, m = duration_inputs(ids_list, int(cfg["duration_max_tokens"]))
        ld = dur(torch.from_numpy(i), torch.from_numpy(f), torch.from_numpy(m)).numpy()
        dur_list = [round_durations(ld[b, :len(x)], float(cfg["duration_length_scale"]),
                                    int(cfg["duration_max_frames"])) for b, x in enumerate(ids_list)]
    acin = acoustic_inputs(ids_list, dur_list)
    audio = ac(*[torch.from_numpy(v) for v in acin]).numpy()
    pcm = [pcm16(np.clip(audio[b, :int(np.sum(d)) * HOP], -1.0, 1.0)) for b, d in enumerate(dur_list)]
    return dur_list, pcm


def verify(dur, ac, cfg, golden, limit):
    g = Path(golden)
    fids = sorted(p.stem for p in g.glob("*.pcm16"))[:limit or None]
    ids_list = [[int(v) for v in (g / f"{f}.ids").read_text().split()] for f in fids]
    gdur = [np.array([int(v) for v in (g / f"{f}.dur").read_text().split()]) for f in fids]
    ref = [np.fromfile(g / f"{f}.pcm16", dtype="<i2") for f in fids]
    res = {}
    for mode, batch in (("batched", True), ("alone", False)):
        if batch:
            d, p = render(dur, ac, cfg, ids_list)
        else:
            d, p = [], []
            for i in ids_list:
                dd, pp = render(dur, ac, cfg, [i])
                d += dd
                p += pp
        same_dur = sum(int(np.array_equal(a, b)) for a, b in zip(d, gdur))
        rows = []
        for a, b in zip(p, ref):
            if a.size != b.size:
                rows.append({"len_mismatch": True})
                continue
            diff = np.abs(a.astype(np.int64) - b.astype(np.int64))
            rows.append({"exact": float(np.mean(diff == 0)), "max": int(diff.max())})
        ok = [r for r in rows if "exact" in r]
        res[mode] = {"fixtures": len(fids), "durations_equal": same_dur, "same_length": len(ok),
                     "exact_mean": float(np.mean([r["exact"] for r in ok])) if ok else None,
                     "exact_min": float(np.min([r["exact"] for r in ok])) if ok else None,
                     "max_abs": int(max(r["max"] for r in ok)) if ok else None}
        res[mode + "_pcm"] = p
    bvsa = [np.array_equal(a, b) for a, b in zip(res["batched_pcm"], res["alone_pcm"])]
    del res["batched_pcm"], res["alone_pcm"]
    res["batched_vs_alone_identical"] = int(sum(bvsa))
    return res


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pack", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--opset", type=int, default=17)
    ap.add_argument("--verify")
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    torch.set_num_threads(max(1, torch.get_num_threads()))
    dur, ac, cfg = build(a.pack)
    out = Path(a.out)
    export(dur, ac, out, a.opset)
    report = {"onnx": [str(out / "sano_duration.onnx"), str(out / "sano_acoustic.onnx")], "opset": a.opset,
              "torch": torch.__version__}
    if a.verify:
        report["verify_torch_cpu_fp32"] = verify(dur, ac, cfg, a.verify, a.limit)
    (out / "export-report.json").write_text(json.dumps(report, indent=1) + "\n")
    print(json.dumps(report))


if __name__ == "__main__":
    main()
