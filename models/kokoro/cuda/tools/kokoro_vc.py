"""ctypes binding for the kokoro-hip engine plus the misaki front end (KPipeline G2P, no model).

The front end is the reference's own G2P (kokoro==0.9.4 KPipeline with model=False), so token
ids and the voice row (pack[len(ps)-1]) match the PyTorch reference exactly.
"""
from __future__ import annotations

import ctypes
import json
import os
from pathlib import Path

import numpy as np

_F = ctypes.POINTER(ctypes.c_float)
_I = ctypes.POINTER(ctypes.c_int)


class Engine:
    def __init__(self, lib: str, weights: str, device: int = 0, arena_mb: int = 6144):
        self.lib = ctypes.CDLL(lib)
        L = self.lib
        L.kk_create.restype = ctypes.c_void_p
        L.kk_create.argtypes = [ctypes.c_char_p, ctypes.c_int, ctypes.c_int]
        L.kk_last_error.restype = ctypes.c_char_p
        L.kk_synth.restype = ctypes.c_int
        L.kk_synth.argtypes = [ctypes.c_void_p, ctypes.c_int, _I, _I, _F, _F, ctypes.POINTER(ctypes.c_ulonglong), _F, _I,
                               ctypes.POINTER(_F), _I, _I]
        L.kk_free.argtypes = [_F]
        L.kk_set_microbatch.argtypes = [ctypes.c_void_p, ctypes.c_int]
        self.h = L.kk_create(weights.encode(), device, arena_mb)
        if not self.h:
            raise RuntimeError('kk_create failed: ' + L.kk_last_error().decode())

    def set_microbatch(self, mb: int):
        self.lib.kk_set_microbatch(self.h, mb)

    def synth(self, reqs, ext_noise=None, forced_dur=None):
        """reqs: list of (token_ids list[int], ref_s float32[256], speed float, seed int).
        Returns list of (audio float32[N], frames)."""
        n = len(reqs)
        ntok = np.array([len(r[0]) for r in reqs], dtype=np.int32)
        toks = np.concatenate([np.asarray(r[0], dtype=np.int32) for r in reqs])
        ref = np.ascontiguousarray(np.stack([np.asarray(r[1], dtype=np.float32).reshape(256) for r in reqs]))
        spd = np.array([r[2] for r in reqs], dtype=np.float32)
        seeds = np.array([r[3] & 0xFFFFFFFFFFFFFFFF for r in reqs], dtype=np.uint64)
        outp = (_F * n)()
        olen = np.zeros(n, dtype=np.int32)
        ofr = np.zeros(n, dtype=np.int32)
        en = None if ext_noise is None else np.ascontiguousarray(ext_noise, dtype=np.float32)
        fd = None if forced_dur is None else np.ascontiguousarray(forced_dur, dtype=np.int32)
        rc = self.lib.kk_synth(self.h, n, ntok.ctypes.data_as(_I), toks.ctypes.data_as(_I), ref.ctypes.data_as(_F),
                               spd.ctypes.data_as(_F), seeds.ctypes.data_as(ctypes.POINTER(ctypes.c_ulonglong)),
                               None if en is None else en.ctypes.data_as(_F), None if fd is None else fd.ctypes.data_as(_I),
                               outp, olen.ctypes.data_as(_I), ofr.ctypes.data_as(_I))
        if rc != 0:
            raise RuntimeError('kk_synth failed: ' + self.lib.kk_last_error().decode())
        res = []
        for i in range(n):
            a = np.ctypeslib.as_array(outp[i], shape=(int(olen[i]),)).copy()
            self.lib.kk_free(outp[i])
            res.append((a, int(ofr[i])))
        return res


class FrontEnd:
    """Reference G2P: text -> list of (phonemes, token_ids, ref_s)."""

    def __init__(self, assets: str, voice: str = 'af_heart'):
        import torch
        from kokoro import KPipeline
        root = Path(assets)
        self.vocab = json.loads((root / 'config.json').read_text())['vocab']
        self.pipe = KPipeline(lang_code=voice[0], repo_id='hexgrad/Kokoro-82M', model=False)
        self.pack = torch.load(root / 'voices' / (voice + '.pt'), map_location='cpu', weights_only=True).numpy()

    def segments(self, text: str):
        out = []
        for r in self.pipe(text):
            ps = r.phonemes
            ids = [0] + [self.vocab[p] for p in ps if p in self.vocab] + [0]
            out.append((ps, ids, self.pack[len(ps) - 1].reshape(256).astype(np.float32)))
        return out
