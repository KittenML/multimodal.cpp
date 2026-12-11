"""Multimodal.cpp IndicConformer CUDA backend.

Front end: the vendor's own TorchScript log-mel preprocessor (assets/preprocessor.ts) on the GPU, one
call per request, exactly as the vendor wrapper runs it. Encoder + CTC/RNNT heads: libmm_indic.so
(models/indic/cuda/mm_indic.cu), called once per cross-request batch with device pointers.
"""
import ctypes
import hashlib
import json
from pathlib import Path

import numpy as np


def read_manifest(weights):
    with open(weights, 'rb') as f:
        if f.read(8) != b'VCIW0001':
            raise ValueError('not a VCIW0001 weight pack')
        hl = int.from_bytes(f.read(8), 'little')
        header = json.loads(f.read(hl))
    base = (16 + hl + 255) // 256 * 256
    lines = ''.join(f"{k} {v['offset']} {v['nbytes']}\n" for k, v in sorted(header['tensors'].items()))
    return header, base, lines


class VCIndic:
    MAX_TOKENS = 1024

    def __init__(self, lib_path, weights, math_mode=0):
        import torch  # load torch (and its cuBLAS) first so both share one libcublas.so.12
        self.torch = torch
        torch.cuda.init()
        self.lib = ctypes.CDLL(str(lib_path))
        self.lib.vci_create.restype = ctypes.c_void_p
        self.lib.vci_create.argtypes = [ctypes.c_char_p, ctypes.c_char_p, ctypes.c_longlong, ctypes.c_int,
                                        ctypes.c_char_p, ctypes.c_int]
        common = [ctypes.c_void_p, ctypes.c_int, ctypes.POINTER(ctypes.c_ulonglong), ctypes.POINTER(ctypes.c_int),
                  ctypes.c_char_p, ctypes.POINTER(ctypes.c_int), ctypes.c_int, ctypes.POINTER(ctypes.c_int)]
        self.lib.vci_ctc.argtypes = common + [ctypes.c_char_p, ctypes.c_int]
        self.lib.vci_rnnt.argtypes = common + [ctypes.POINTER(ctypes.c_int), ctypes.c_char_p, ctypes.c_int]
        self.lib.vci_encode.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.POINTER(ctypes.c_ulonglong),
                                        ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_float), ctypes.c_int,
                                        ctypes.c_char_p, ctypes.c_int]
        self.header, base, manifest = read_manifest(weights)
        err = ctypes.create_string_buffer(512)
        self.h = self.lib.vci_create(str(weights).encode(), manifest.encode(), base, int(math_mode), err, 512)
        if not self.h:
            raise RuntimeError('vci_create failed: ' + err.value.decode())
        self.math_mode = math_mode

    def _ptrs(self, feats):
        n = len(feats)
        ptrs = (ctypes.c_ulonglong * n)(*[f.data_ptr() for f in feats])
        Ts = (ctypes.c_int * n)(*[int(f.shape[-1]) for f in feats])
        return n, ptrs, Ts

    def run(self, feats, lang, decoding):
        """feats: list of contiguous float32 CUDA tensors [80, T] (or [1, 80, T]). Returns token id lists."""
        self.torch.cuda.current_stream().synchronize()
        n, ptrs, Ts = self._ptrs(feats)
        cap = self.MAX_TOKENS
        out = (ctypes.c_int * (n * cap))()
        counts = (ctypes.c_int * n)()
        err = ctypes.create_string_buffer(512)
        if decoding == 'ctc':
            rc = self.lib.vci_ctc(self.h, n, ptrs, Ts, lang.encode(), out, cap, counts, err, 512)
        else:
            steps = ctypes.c_int(0)
            rc = self.lib.vci_rnnt(self.h, n, ptrs, Ts, lang.encode(), out, cap, counts, ctypes.byref(steps), err, 512)
        if rc != 0:
            raise RuntimeError('vci failed: ' + err.value.decode())
        res = []
        for i in range(n):
            c = counts[i]
            if c > cap:
                raise RuntimeError('token capacity exceeded')
            res.append(list(out[i * cap:i * cap + c]))
        return res

    def encode(self, feats):
        self.torch.cuda.current_stream().synchronize()
        n, ptrs, Ts = self._ptrs(feats)
        sub = lambda L: int(np.floor((L - 1) / 2.0 + 1.0))
        rows = [sub(sub(sub(int(f.shape[-1])))) for f in feats]
        buf = np.empty((sum(rows), 1024), dtype=np.float32)
        err = ctypes.create_string_buffer(512)
        rc = self.lib.vci_encode(self.h, n, ptrs, Ts, buf.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                                 sum(rows), err, 512)
        if rc != 0:
            raise RuntimeError('vci_encode failed: ' + err.value.decode())
        out, o = [], 0
        for r in rows:
            out.append(buf[o:o + r])
            o += r
        return out


class VCBackend:
    """Backend with the board BatchScheduler contract: infer_batch(list of PCM16 bytes) -> list of dicts."""

    def __init__(self, assets, lib_path, weights, decoding, math_mode=0, language='hi', engine=None):
        import torch
        self.torch = torch
        self.assets = Path(assets)
        self.decoding, self.language = decoding, language
        self.pre = torch.jit.load(str(self.assets / 'assets/preprocessor.ts'), map_location='cuda').eval()
        self.vocab = json.loads((self.assets / 'assets/vocab.json').read_text())
        # pipeline workers share one engine (one weight copy); the engine serialises GPU work with a
        # mutex and ctypes releases the GIL, so one worker's front end overlaps another's encoder call
        self.engine = engine or VCIndic(lib_path, weights, math_mode)
        lib_sha = hashlib.sha256(Path(lib_path).read_bytes()).hexdigest()
        self.identity = {
            'engine': 'multimodal-indic-cuda-' + decoding, 'device': 'cuda', 'decoding': decoding,
            'precision': 'T32 (TF32 tensor-core GEMMs)' if math_mode else 'F32 (FP32 FFMA GEMMs, TF32 off)',
            'library_sha256': lib_sha, 'weights': str(weights), 'frontend': 'vendor TorchScript preprocessor on CUDA',
            'continuous_batching': False, 'cross_request_batching': True,
            'batching': 'varlen packed rows, no padding; per-sequence attention/conv boundaries',
            'rnnt_max_symbols': 10, 'streaming': 'NOT SUPPORTED', 'response_cache': False,
            'gpu': torch.cuda.get_device_name(0), 'torch': torch.__version__}

    def features(self, pcms):
        torch = self.torch
        feats = []
        with torch.inference_mode():
            for pcm in pcms:
                wav = np.frombuffer(pcm, dtype='<i2').astype(np.float32) / 32768
                x = torch.from_numpy(wav).unsqueeze(0).to('cuda')
                f, _ = self.pre(input_signal=x, length=torch.tensor([x.shape[-1]], device='cuda'))
                feats.append(f[0].contiguous())
        return feats

    def detok(self, ids):
        return ''.join(self.vocab[self.language][x] for x in ids).replace('▁', ' ').strip()

    def infer_batch(self, pcms):
        feats = self.features(pcms)
        ids = self.engine.run(feats, self.language, self.decoding)
        return [{'text': self.detok(t), 'language': self.language, 'segments': None} for t in ids]
