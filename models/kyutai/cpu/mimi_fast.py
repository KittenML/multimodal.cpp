"""Mimi decoder speed patch: ConvTranspose1d as one GEMM + overlap-add.

PyTorch CPU runs Mimi's transposed convolutions on its slow reference path
(aten::slow_conv_transpose2d: 17.9 ms per streaming call for the 1024->512, k=16, s=8 layer at
B=4, 32% of Mimi decode).  The same fp32 arithmetic as one matmul plus F.fold (overlap-add):
  cols[b, co*K + k, t] = sum_ci x[b, ci, t] * W[ci, co, k]
  y[b, co, t*S + k]   += cols[b, co*K + k, t]          (+ bias)
Same precision class (fp32); only the summation order differs from the reference kernel.
"""
from __future__ import annotations

import types

import torch
from torch.nn import functional as F


def _gemm_convtr_forward(self, x):
    conv = self.convtr
    W = conv.weight                      # [Cin, Cout, K]
    Cin, Cout, K = W.shape
    S = conv.stride[0]
    if self._vc_wm is None or self._vc_wm_src is not W:
        self._vc_wm = W.detach().reshape(Cin, Cout * K).contiguous()
        self._vc_wm_src = W
    B, _, T = x.shape
    cols = torch.matmul(x.transpose(1, 2), self._vc_wm).transpose(1, 2)   # [B, Cout*K, T]
    L = (T - 1) * S + K
    y = F.fold(cols, output_size=(1, L), kernel_size=(1, K), stride=(1, S)).squeeze(2)
    if conv.bias is not None:
        y = y + conv.bias[:, None]
    return y


def patch_mimi(mimi) -> int:
    from moshi.modules.conv import NormConvTranspose1d
    n = 0
    for m in mimi.modules():
        if isinstance(m, NormConvTranspose1d):
            c = m.convtr
            if (c.groups == 1 and c.dilation[0] == 1 and c.padding[0] == 0 and c.output_padding[0] == 0
                    and not hasattr(c, 'parametrizations')):
                m._vc_wm = None
                m._vc_wm_src = None
                m.forward = types.MethodType(_gemm_convtr_forward, m)
                n += 1
    return n


def check(mimi, B=4, T=3):
    """Max abs error of every patched layer vs nn.ConvTranspose1d on random input."""
    from moshi.modules.conv import NormConvTranspose1d
    out = []
    with torch.no_grad():
        for m in mimi.modules():
            if isinstance(m, NormConvTranspose1d) and getattr(m, '_vc_wm', 'x') != 'x':
                x = torch.randn(B, m.convtr.in_channels, T)
                ref = m.convtr(x)
                got = m.forward(x)
                out.append(float((ref - got).abs().max() / ref.abs().max()))
    return out
