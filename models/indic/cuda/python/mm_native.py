"""ctypes wrapper over the IndicConformer CUDA engine's C API (models/indic/cuda/indic_cuda.h), for the lane's parity
and screening tools. Not on the serving path (the server links the same engine into libmultimodal)."""
import ctypes
import json

import numpy as np

_P = ctypes.POINTER


class Native:
    def __init__(self, lib, pack, math=0, algo_cache='', fixed_rows=0, rnnt_w=16, gemm_search=0):
        self.lib = L = ctypes.CDLL(str(lib))
        L.vci_open.restype = ctypes.c_void_p
        L.vci_open.argtypes = [ctypes.c_char_p, ctypes.c_int, ctypes.c_char_p, ctypes.c_int, ctypes.c_int,
                               ctypes.c_int, ctypes.c_char_p, ctypes.c_int]
        L.vci_pretune.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_char_p, ctypes.c_int]
        L.vci_transcribe.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_int, _P(_P(ctypes.c_float)),
                                     _P(ctypes.c_int), _P(ctypes.c_char_p), _P(ctypes.c_int), ctypes.c_int,
                                     _P(ctypes.c_int), _P(ctypes.c_int), ctypes.c_char_p, ctypes.c_int]
        L.vci_features.argtypes = [ctypes.c_void_p, _P(ctypes.c_float), ctypes.c_int, _P(ctypes.c_float),
                                   ctypes.c_int, ctypes.c_char_p, ctypes.c_int]
        L.vci_vocab.argtypes = [ctypes.c_void_p, ctypes.c_char_p, _P(ctypes.c_char_p), _P(ctypes.c_size_t)]
        L.vci_meta.restype = ctypes.c_char_p
        L.vci_meta.argtypes = [ctypes.c_void_p, ctypes.c_char_p]
        L.vci_stats.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_int]
        L.vci_destroy.argtypes = [ctypes.c_void_p]
        err = ctypes.create_string_buffer(1024)
        self.h = L.vci_open(str(pack).encode(), int(math), algo_cache.encode(), int(fixed_rows), int(rnnt_w),
                            int(gemm_search), err, 1024)
        if not self.h:
            raise RuntimeError('vci_open: ' + err.value.decode())
        self.vocab = {}
        for lang in L.vci_meta(self.h, b'langs').decode().split(','):
            d, n = ctypes.c_char_p(), ctypes.c_size_t()
            if L.vci_vocab(self.h, lang.encode(), ctypes.byref(d), ctypes.byref(n)) == 0:
                self.vocab[lang] = ctypes.string_at(d, n.value).decode('utf-8').split('\n')

    def pretune(self, rows):
        err = ctypes.create_string_buffer(1024)
        if self.lib.vci_pretune(self.h, int(rows), err, 1024):
            raise RuntimeError('vci_pretune: ' + err.value.decode())

    def stats(self):
        b = ctypes.create_string_buffer(4096)
        self.lib.vci_stats(self.h, b, 4096)
        return json.loads(b.value.decode())

    def features(self, pcm):
        x = np.ascontiguousarray(pcm, dtype=np.float32)
        cap = (len(x) // 160 + 2) * 80
        out = np.empty(cap, np.float32)
        err = ctypes.create_string_buffer(1024)
        T = self.lib.vci_features(self.h, x.ctypes.data_as(_P(ctypes.c_float)), len(x),
                                  out.ctypes.data_as(_P(ctypes.c_float)), cap, err, 1024)
        if T < 0:
            raise RuntimeError('vci_features: ' + err.value.decode())
        return out[:80 * T].reshape(80, T)

    def detok(self, ids, lang):
        v = self.vocab[lang]
        return ''.join(v[i] for i in ids if 0 <= i < len(v) and i != 256).replace('▁', ' ').strip()

    def transcribe(self, pcms, langs, decoding='ctc'):
        """pcms: list of float32 arrays (16 kHz, int16/32768 scale); langs: list of language keys."""
        n = len(pcms)
        xs = [np.ascontiguousarray(p, dtype=np.float32) for p in pcms]
        ptrs = (_P(ctypes.c_float) * n)(*[x.ctypes.data_as(_P(ctypes.c_float)) for x in xs])
        ns = (ctypes.c_int * n)(*[len(x) for x in xs])
        lb = [l.encode() for l in langs]
        lp = (ctypes.c_char_p * n)(*lb)
        def enc_rows(n):
            L = n // 160 + 1
            for _ in range(3):
                L = (L - 1) // 2 + 1
            return L
        rows = [enc_rows(len(x)) for x in xs]
        cap = max(rows) * (10 if decoding == 'rnnt' else 1) + 1
        out = (ctypes.c_int * (n * cap))()
        counts = (ctypes.c_int * n)()
        steps = (ctypes.c_int * 1)()
        err = ctypes.create_string_buffer(1024)
        rc = self.lib.vci_transcribe(self.h, 1 if decoding == 'rnnt' else 0, n, ptrs, ns, lp, out, cap, counts, steps,
                                     err, 1024)
        if rc:
            raise RuntimeError('vci_transcribe: ' + err.value.decode())
        res = []
        for i in range(n):
            c = counts[i]
            if c > cap:
                raise RuntimeError('token capacity exceeded')
            res.append(self.detok(list(out[i * cap:i * cap + c]), langs[i]))
        return res

    def close(self):
        if self.h:
            self.lib.vci_destroy(self.h)
            self.h = None
