"""Python binding for the HIP depformer frame program (kdep.hip).

`KDep(lm)` reads weight pointers straight from the loaded moshi LMModel (no copy except the fp32 norm
weights and the per-codebook embedding tables, which are precomputed once with the module itself).
`KDep.frame(text_token, transformer_out)` replaces `LMGen.depformer_step` (cfg_coef == 1, distilled cfg):
it returns [B, 32] int64 audio tokens. It only launches kernels on the current stream, so it can be
captured by moshi's CUDAGraphed / torch.cuda.graph.
"""
from __future__ import annotations

import ctypes
import os
from pathlib import Path

import torch

NSETS, NL, NQ = 11, 4, 32


class KDepWeights(ctypes.Structure):
    _fields_ = [
        ('qkv', (ctypes.c_void_p * NL) * NSETS), ('o', (ctypes.c_void_p * NL) * NSETS),
        ('gu', (ctypes.c_void_p * NL) * NSETS), ('down', (ctypes.c_void_p * NL) * NSETS),
        ('n1', ctypes.c_void_p * NL), ('n2', ctypes.c_void_p * NL),
        ('hn', ctypes.c_void_p * NQ), ('head', ctypes.c_void_p * NQ), ('emb', ctypes.c_void_p * NQ),
        ('sched', ctypes.c_int * NQ),
        ('eps1', ctypes.c_float * NL), ('eps2', ctypes.c_float * NL), ('epsh', ctypes.c_float * NQ),
    ]


def _lib():
    path = os.environ.get('KDEP_LIB', str(Path(__file__).with_name('libkdep.so')))
    lib = ctypes.CDLL(path)
    lib.kdep_frame.restype = ctypes.c_int
    lib.kdep_frame.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
                               ctypes.c_void_p, ctypes.c_void_p, ctypes.c_ulonglong, ctypes.c_float, ctypes.c_int,
                               ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int]
    lib.kdep_workspace_bytes.restype = ctypes.c_size_t
    lib.kdep_workspace_bytes.argtypes = [ctypes.c_int]
    return lib


def _norm(mod):
    """(fp32 alpha tensor, eps) for a moshi RMSNorm, (None, 0) for Identity."""
    if isinstance(mod, torch.nn.Identity):
        return None, 0.0
    assert hasattr(mod, 'alpha'), type(mod)
    assert getattr(mod, 'dtype', torch.float32) in (torch.float32, None), mod.dtype
    return mod.alpha.detach().reshape(-1).float().contiguous(), float(mod.eps)


class KDep:
    def __init__(self, lm, temp: float = 0.6, top_k: int = 250, seed: int = 0, path: int | None = None):
        # path 0: FFMA GEMV kernels; 1: WMMA kernels (batch invariant). Default from KDEP_PATH (1).
        self.path = int(os.environ.get('KDEP_PATH', '1')) if path is None else path
        self.lib = _lib()
        self.lm = lm
        dev = lm.device
        dep = lm.depformer
        assert lm.dep_q == NQ and len(dep.layers) == NL and lm.depformer_multi_linear
        sched = list(lm.depformer_weights_per_step_schedule)
        assert len(sched) == NQ and max(sched) == NSETS - 1
        w = KDepWeights()
        self._keep = []

        def ptr(t):
            assert t.is_contiguous() and t.device == dev
            self._keep.append(t)
            return t.data_ptr()

        for l, layer in enumerate(dep.layers):
            sa = layer.self_attn
            assert len(sa.in_projs) == NSETS and sa.rope is None and sa.kv_repeat == 1
            for s in range(NSETS):
                w.qkv[s][l] = ptr(sa.in_projs[s].weight.detach())
                w.o[s][l] = ptr(sa.out_projs[s].weight.detach())
                w.gu[s][l] = ptr(layer.gating[s].linear_in.weight.detach())
                w.down[s][l] = ptr(layer.gating[s].linear_out.weight.detach())
            a1, e1 = _norm(layer.norm1)
            a2, e2 = _norm(layer.norm2)
            w.n1[l], w.eps1[l] = ptr(a1), e1
            w.n2[l], w.eps2[l] = ptr(a2), e2
        with torch.no_grad():
            for k in range(NQ):
                a, e = _norm(lm.depformer_norms[k])
                w.hn[k] = ptr(a) if a is not None else None
                w.epsh[k] = e
                w.head[k] = ptr(lm.linears[k].weight.detach())
                w.sched[k] = sched[k]
                if k >= 1:
                    emb = lm.depformer_emb[k - 1]
                    ids = torch.arange(emb.num_embeddings, device=dev)[None]
                    table = emb(ids)[0].to(lm.dtype).contiguous()   # [card+1, 1024], module semantics
                    w.emb[k] = ptr(table)
            # one GEMM for the 11 in-projections: [11*1024, 2048]
            self.w_in = torch.cat([m.weight.detach() for m in lm.depformer_in], 0).contiguous()
        assert all(t.dtype == torch.bfloat16 for t in [self.w_in]), 'X tier expects bf16 weights'
        self.w = w
        self.temp, self.top_k, self.seed = temp, top_k, seed
        self.ctr = torch.zeros(1, dtype=torch.int64, device=dev)   # persistent RNG frame counter
        self._ws = {}

    def _workspace(self, B):
        ws = self._ws.get(B)
        if ws is None:
            ws = torch.empty(int(self.lib.kdep_workspace_bytes(B)), dtype=torch.uint8, device=self.lm.device)
            self._ws[B] = ws
        return ws

    def frame(self, text_token: torch.Tensor, transformer_out: torch.Tensor, dbg_logits=None) -> torch.Tensor:
        lm = self.lm
        B = text_token.shape[0]
        tout = transformer_out.reshape(B, -1)
        P = torch.mm(tout, self.w_in.t())                          # [B, 11*1024] bf16
        E0 = lm.depformer_text_emb(text_token[:, None])[:, 0].contiguous()   # [B, 1024]
        out = torch.empty(B, NQ, dtype=torch.long, device=tout.device)
        ws = self._workspace(B)
        stream = torch.cuda.current_stream().cuda_stream
        rc = self.lib.kdep_frame(ctypes.byref(self.w), B, P.data_ptr(), E0.data_ptr(), out.data_ptr(), ws.data_ptr(),
                                 self.ctr.data_ptr(), self.seed, self.temp, self.top_k,
                                 dbg_logits.data_ptr() if dbg_logits is not None else None, stream, self.path)
        if rc != 0:
            raise RuntimeError(f'kdep_frame launch error {rc}')
        return out


def install(kdep_for_lm):
    """Monkeypatch moshi LMGen.depformer_step to use the native program (cfg_coef must be 1)."""
    import moshi.models.lm as lmmod
    orig = lmmod.LMGen.depformer_step

    def depformer_step(self, text_token, transformer_out):
        assert self.cfg_coef == 1.0, 'native depformer supports distilled cfg only'
        assert self.temp == kdep_for_lm.temp and self.top_k == kdep_for_lm.top_k
        return kdep_for_lm.frame(text_token, transformer_out)

    lmmod.LMGen.depformer_step = depformer_step
    return orig
