"""NeMo-equivalent FastConformer encoder + CTC head for IndicConformer 600M (PyTorch).

Two roles:
  1. Executable spec for the Multimodal.cpp Indic engine (per-layer reference activations).
  2. The "NeMo-equivalent PyTorch" competitor arm (plan INDIC-08/INDIC-10b): the same operations NeMo's
     ConformerEncoder runs (ConvSubsampling dw_striding x8, RelPositionalEncoding with xscale, macaron
     ConformerLayer, RelPositionMultiHeadAttention with NeMo's rel_shift, ConformerConvolution with BN folded).
     Weights come from the vendor ONNX initializers (the pinned revision ships no .nemo checkpoint).

Structure and constants were read from encoder.onnx @ 2a77d305 (models/indic/hip/tools/onnx_inspect.py):
LayerNorm eps 1e-5 (decomposed in ONNX), xscale 32.0, fc_factor 0.5, 1/sqrt(128) score scale, mask fill
-10000.0, pos table 9999 x 1024 (max_len 5000), CTC head = Conv1d 1024->5633 (raw logits, no log_softmax).
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

D_MODEL, N_LAYERS, N_HEADS, D_K, D_FF, CONV_K, SUB_CH, N_MELS = 1024, 24, 8, 128, 4096, 9, 256, 80
BLANK_LOCAL = 256


def calc_length(lengths: torch.Tensor) -> torch.Tensor:
    """NeMo calc_length for 3 stride-2 convs, kernel 3, padding 1+1 (all_paddings=2), floor mode."""
    lengths = lengths.to(torch.float32)
    for _ in range(3):
        lengths = torch.floor((lengths + 2.0 - 3.0) / 2.0 + 1.0)
    return lengths.to(torch.int64)


class Subsampling(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(1, SUB_CH, 3, 2, 1), nn.ReLU(),
            nn.Conv2d(SUB_CH, SUB_CH, 3, 2, 1, groups=SUB_CH), nn.Conv2d(SUB_CH, SUB_CH, 1), nn.ReLU(),
            nn.Conv2d(SUB_CH, SUB_CH, 3, 2, 1, groups=SUB_CH), nn.Conv2d(SUB_CH, SUB_CH, 1), nn.ReLU())
        self.out = nn.Linear(SUB_CH * (N_MELS // 8), D_MODEL)

    def forward(self, x, lengths):            # x: (B, T, F)
        x = self.conv(x.unsqueeze(1))         # (B, C, T', F')
        b, c, t, f = x.shape
        x = self.out(x.transpose(1, 2).reshape(b, t, -1))
        return x, calc_length(lengths)


class FeedForward(nn.Module):
    def __init__(self):
        super().__init__()
        self.linear1, self.linear2 = nn.Linear(D_MODEL, D_FF), nn.Linear(D_FF, D_MODEL)

    def forward(self, x):
        h = self.linear1(x)
        return self.linear2(h * torch.sigmoid(h))


class RelPosMHA(nn.Module):
    def __init__(self):
        super().__init__()
        self.linear_q, self.linear_k, self.linear_v = (nn.Linear(D_MODEL, D_MODEL) for _ in range(3))
        self.linear_out = nn.Linear(D_MODEL, D_MODEL)
        self.linear_pos = nn.Linear(D_MODEL, D_MODEL, bias=False)
        self.pos_bias_u = nn.Parameter(torch.zeros(N_HEADS, D_K))
        self.pos_bias_v = nn.Parameter(torch.zeros(N_HEADS, D_K))

    @staticmethod
    def rel_shift(x):                          # NeMo RelPositionMultiHeadAttention.rel_shift
        b, h, qlen, pos_len = x.size()
        x = F.pad(x, pad=(1, 0))
        x = x.view(b, h, -1, qlen)
        return x[:, :, 1:].view(b, h, qlen, pos_len)

    def forward(self, x, pos_emb, mask):       # mask: (B, T, T) True = masked, or None
        b, t, _ = x.shape
        q = self.linear_q(x).view(b, t, N_HEADS, D_K)
        k = self.linear_k(x).view(b, t, N_HEADS, D_K).transpose(1, 2)
        v = self.linear_v(x).view(b, t, N_HEADS, D_K).transpose(1, 2)
        p = self.linear_pos(pos_emb).view(pos_emb.size(0), -1, N_HEADS, D_K).transpose(1, 2)
        q_u = (q + self.pos_bias_u).transpose(1, 2)
        q_v = (q + self.pos_bias_v).transpose(1, 2)
        bd = self.rel_shift(torch.matmul(q_v, p.transpose(-2, -1)))
        ac = torch.matmul(q_u, k.transpose(-2, -1))
        scores = (ac + bd[:, :, :, :t]) / math.sqrt(D_K)
        if mask is not None:
            m = mask.unsqueeze(1)
            attn = torch.softmax(scores.masked_fill(m, -10000.0), dim=-1).masked_fill(m, 0.0)
        else:
            attn = torch.softmax(scores, dim=-1)
        out = torch.matmul(attn, v).transpose(1, 2).reshape(b, t, D_MODEL)
        return self.linear_out(out)


class ConvModule(nn.Module):
    def __init__(self):
        super().__init__()
        self.pointwise_conv1 = nn.Conv1d(D_MODEL, 2 * D_MODEL, 1)
        self.depthwise_conv = nn.Conv1d(D_MODEL, D_MODEL, CONV_K, padding=(CONV_K - 1) // 2, groups=D_MODEL)  # BN folded
        self.pointwise_conv2 = nn.Conv1d(D_MODEL, D_MODEL, 1)

    def forward(self, x, pad_mask):            # pad_mask: (B, T) True = padding, or None
        x = self.pointwise_conv1(x.transpose(1, 2))
        x = F.glu(x, dim=1)
        if pad_mask is not None:
            x = x.masked_fill(pad_mask.unsqueeze(1), 0.0)
        x = self.depthwise_conv(x)
        x = x * torch.sigmoid(x)
        return self.pointwise_conv2(x).transpose(1, 2)


class ConformerLayer(nn.Module):
    def __init__(self):
        super().__init__()
        ln = lambda: nn.LayerNorm(D_MODEL, eps=1e-5)
        self.norm_feed_forward1, self.feed_forward1 = ln(), FeedForward()
        self.norm_self_att, self.self_attn = ln(), RelPosMHA()
        self.norm_conv, self.conv = ln(), ConvModule()
        self.norm_feed_forward2, self.feed_forward2 = ln(), FeedForward()
        self.norm_out = ln()

    def forward(self, x, pos_emb, att_mask, pad_mask):
        x = x + 0.5 * self.feed_forward1(self.norm_feed_forward1(x))
        x = x + self.self_attn(self.norm_self_att(x), pos_emb, att_mask)
        x = x + self.conv(self.norm_conv(x), pad_mask)
        x = x + 0.5 * self.feed_forward2(self.norm_feed_forward2(x))
        return self.norm_out(x)


class FastConformerEncoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.pre_encode = Subsampling()
        self.layers = nn.ModuleList(ConformerLayer() for _ in range(N_LAYERS))
        self.register_buffer('pe', torch.zeros(1, 9999, D_MODEL), persistent=True)

    def forward(self, feats, lengths):          # feats: (B, 80, T) like the ONNX input; returns (B, T', 1024)
        x, lengths = self.pre_encode(feats.transpose(1, 2), lengths)
        x = x * 32.0                              # RelPositionalEncoding xscale = sqrt(d_model)
        t = x.size(1)
        center = self.pe.size(1) // 2 + 1
        pos_emb = self.pe[:, center - t: center + t - 1]
        if x.size(0) > 1 or int(lengths.min()) < t:
            valid = torch.arange(t, device=x.device)[None, :] < lengths[:, None]
            att_mask = ~(valid[:, None, :] & valid[:, :, None])
            pad_mask = ~valid
        else:
            att_mask = pad_mask = None             # single unpadded request: masks are all-False in NeMo
        for layer in self.layers:
            x = layer(x, pos_emb, att_mask, pad_mask)
        return x, lengths


class CTCHead(nn.Module):
    """Language-sliced CTC head: logits only for the 257 columns of one language (blank last)."""

    def __init__(self, weight_full: torch.Tensor, bias_full: torch.Tensor, cols: list[int]):
        super().__init__()
        idx = torch.tensor(cols)
        self.weight = nn.Parameter(weight_full[idx].clone())   # (257, 1024)
        self.bias = nn.Parameter(bias_full[idx].clone())

    def forward(self, x):                        # (B, T, 1024) -> (B, T, 257)
        return F.linear(x, self.weight, self.bias)


# ---------------------------------------------------------------- weights

def onnx_encoder_state(onnx_path: str) -> dict[str, np.ndarray]:
    """Map vendor encoder.onnx initializers to NeMo/PyTorch parameter names and layouts."""
    import onnx
    from onnx import numpy_helper
    m = onnx.load(onnx_path, load_external_data=True)
    g = m.graph
    inits = {i.name: i for i in g.initializer}
    out: dict[str, np.ndarray] = {}
    for n in g.node:
        if not (n.name.startswith('/pre_encode') or n.name.startswith('/layers.')):
            continue
        for pos, name in enumerate(n.input):
            if name not in inits:
                continue
            arr = numpy_helper.to_array(inits[name])
            if not name.startswith('onnx::'):
                key = name
            else:
                base = '.'.join(n.name.strip('/').split('/')[:-1])
                if n.op_type == 'MatMul':
                    key, arr = base + '.weight', arr.T
                elif n.op_type == 'Conv':
                    key = base + ('.weight' if pos == 1 else '.bias')
                else:
                    raise ValueError(f'unexpected anonymous initializer {name} on {n.name}')
            if n.op_type == 'MatMul' and not name.startswith('onnx::'):
                raise ValueError(f'named MatMul weight {name}')
            if key in out and not np.array_equal(out[key], arr):
                raise ValueError(f'conflicting tensors for {key}')
            out[key] = np.ascontiguousarray(arr.astype(np.float32))
    # position table: the Slice feeding /pos_enc/Slice (a Constant node with external data, or an initializer)
    pe = None
    for n in g.node:
        if n.name == '/pos_enc/Slice':
            src = n.input[0]
            if src in inits:
                pe = numpy_helper.to_array(inits[src])
            else:
                for c in g.node:
                    if c.op_type == 'Constant' and c.output[0] == src:
                        pe = numpy_helper.to_array(c.attribute[0].t)
    if pe is None:
        raise ValueError('position table not found')
    out['pe'] = np.ascontiguousarray(pe.reshape(1, -1, D_MODEL).astype(np.float32))
    return out


def onnx_ctc_state(onnx_path: str) -> tuple[np.ndarray, np.ndarray]:
    import onnx
    from onnx import numpy_helper
    m = onnx.load(onnx_path, load_external_data=True)
    w = b = None
    for i in m.graph.initializer:
        a = numpy_helper.to_array(i)
        if a.ndim == 3:
            w = a[:, :, 0]
        elif a.ndim == 1:
            b = a
    return np.ascontiguousarray(w.astype(np.float32)), np.ascontiguousarray(b.astype(np.float32))


def language_columns(assets: str, lang: str) -> list[int]:
    mask = json.loads((Path(assets) / 'language_masks.json').read_text())[lang]
    cols = [i for i, keep in enumerate(mask) if keep]
    assert len(cols) == 257 and cols[-1] == 5632, 'expected 256 language tokens + shared blank last'
    return cols


def build(assets: str, lang: str = 'hi', device='cpu', state=None):
    """Return (encoder, ctc_head, vocab) with vendor weights loaded (strict)."""
    state = state or onnx_encoder_state(str(Path(assets) / 'encoder.onnx'))
    enc = FastConformerEncoder()
    missing, unexpected = enc.load_state_dict({k: torch.from_numpy(v) for k, v in state.items()}, strict=False)
    if missing or unexpected:
        raise ValueError(f'state mismatch: missing={missing} unexpected={unexpected}')
    w, b = onnx_ctc_state(str(Path(assets) / 'ctc_decoder.onnx'))
    head = CTCHead(torch.from_numpy(w), torch.from_numpy(b), language_columns(assets, lang))
    vocab = json.loads((Path(assets) / 'vocab.json').read_text())[lang]
    return enc.eval().to(device), head.eval().to(device), vocab


def ctc_text(frame_ids, vocab) -> str:
    """unique_consecutive, drop blank (local 256), join pieces, '▁' -> ' ', strip (vendor model_onnx.py:71-84)."""
    out, prev = [], None
    for i in frame_ids:
        i = int(i)
        if i != prev and i != BLANK_LOCAL:
            out.append(vocab[i])
        prev = i
    return ''.join(out).replace('▁', ' ').strip()
