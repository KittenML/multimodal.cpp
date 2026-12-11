"""ctypes binding for libindic_hip.so (Multimodal.cpp IndicConformer HIP engine)."""
import ctypes
import json
from pathlib import Path

import numpy as np

_HERE = Path(__file__).resolve().parent


class IndicHip:
    def __init__(self, pack: str, lang: str = 'hi', n3max: int = 2048, bmax: int = 64, tmax: int = 2048,
                 lib: str | None = None, use_graph: bool = False, timing: bool = False):
        self.lib = ctypes.CDLL(lib or str(_HERE / 'libindic_hip.so'))
        L = self.lib
        L.vci_error.restype = ctypes.c_char_p
        L.vci_create.restype = ctypes.c_void_p
        L.vci_create.argtypes = [ctypes.c_char_p, ctypes.c_char_p, ctypes.c_int, ctypes.c_int, ctypes.c_int]
        L.vci_set_options.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_int]
        L.vci_run.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.POINTER(ctypes.c_void_p), ctypes.POINTER(ctypes.c_int),
                              ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_int)]
        L.vci_stage_ms.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_float)]
        L.vci_vram_bytes.restype = ctypes.c_long
        L.vci_vram_bytes.argtypes = [ctypes.c_void_p]
        L.vci_copy_buffer.restype = ctypes.c_long
        L.vci_copy_buffer.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_void_p, ctypes.c_long]
        L.vci_destroy.argtypes = [ctypes.c_void_p]
        self.h = L.vci_create(pack.encode(), lang.encode(), n3max, bmax, tmax)
        if not self.h:
            raise RuntimeError('vci_create: ' + L.vci_error().decode())
        self.n3max, self.bmax = n3max, bmax
        self.set_options(use_graph, timing)
        self._ids = np.zeros(n3max, dtype=np.int32)

    def set_options(self, use_graph: bool, timing: bool):
        self.lib.vci_set_options(self.h, int(use_graph), int(timing))

    def set_blas_tune(self, on: bool):
        self.lib.vci_set_blas_tune.argtypes = [ctypes.c_void_p, ctypes.c_int]
        self.lib.vci_set_blas_tune(self.h, int(on))

    def blas_tune_log(self) -> dict:
        self.lib.vci_blas_tune_dump.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_int]
        buf = ctypes.create_string_buffer(1 << 20)
        self.lib.vci_blas_tune_dump(self.h, buf, 1 << 20)
        return {l.split()[0]: (float(l.split()[1]), float(l.split()[2])) for l in buf.value.decode().splitlines()}

    def set_attn(self, v2: bool):
        self.lib.vci_set_attn.argtypes = [ctypes.c_void_p, ctypes.c_int]
        self.lib.vci_set_attn(self.h, int(v2))

    def set_gemm(self, mode: int, split_down: int = 0, split_1024: int = 0, hybrid_max_m: int = 0):
        """mode 0 = rocBLAS + separate epilogues; 1 = own batch-invariant sgemm_nt (fused epilogues, split-K) at all M;
        2 = hybrid: own kernels when the packed batch has <= hybrid_max_m encoder frames, rocBLAS above."""
        self.lib.vci_set_gemm.argtypes = [ctypes.c_void_p] + [ctypes.c_int] * 4
        if self.lib.vci_set_gemm(self.h, mode, split_down, split_1024, hybrid_max_m) < 0:
            raise RuntimeError(self.lib.vci_error().decode())

    def run(self, pcms: list[np.ndarray]) -> list[np.ndarray]:
        """pcms: float32 arrays (PCM16/32768). Returns per-request CTC frame ids (local 0..256)."""
        B = len(pcms)
        arrs = [np.ascontiguousarray(p, dtype=np.float32) for p in pcms]
        ptrs = (ctypes.c_void_p * B)(*[a.ctypes.data for a in arrs])
        ns = (ctypes.c_int * B)(*[len(a) for a in arrs])
        tout = (ctypes.c_int * B)()
        n = self.lib.vci_run(self.h, B, ptrs, ns, self._ids.ctypes.data_as(ctypes.POINTER(ctypes.c_int)), tout)
        if n < 0:
            raise RuntimeError('vci_run: ' + self.lib.vci_error().decode())
        out, o = [], 0
        for r in range(B):
            out.append(self._ids[o:o + tout[r]].copy())
            o += tout[r]
        return out

    def stage_ms(self):
        a = (ctypes.c_float * 4)()
        self.lib.vci_stage_ms(self.h, a)
        return {'frontend': a[0], 'subsampling': a[1], 'encoder': a[2], 'head_d2h': a[3]}

    def vram_bytes(self) -> int:
        return int(self.lib.vci_vram_bytes(self.h))

    def buffer(self, name: str, n: int) -> np.ndarray:
        a = np.zeros(n, dtype=np.float32)
        if self.lib.vci_copy_buffer(self.h, name.encode(), a.ctypes.data, n) < 0:
            raise RuntimeError(self.lib.vci_error().decode())
        return a


def load_vocab(assets: str, lang: str = 'hi'):
    return json.loads((Path(assets) / 'assets' / 'vocab.json').read_text())[lang]


def ctc_text(frame_ids, vocab, blank=256) -> str:
    out, prev = [], None
    for i in frame_ids:
        i = int(i)
        if i != prev and i != blank:
            out.append(vocab[i])
        prev = i
    return ''.join(out).replace('▁', ' ').strip()


def _profile_api(lib):
    lib.vci_set_profile.argtypes = [ctypes.c_void_p, ctypes.c_int]
    lib.vci_profile_dump.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_int]


def set_profile(eng: 'IndicHip', on: bool):
    _profile_api(eng.lib)
    eng.lib.vci_set_profile(eng.h, int(on))


def profile_dump(eng: 'IndicHip') -> dict:
    _profile_api(eng.lib)
    buf = ctypes.create_string_buffer(1 << 16)
    eng.lib.vci_profile_dump(eng.h, buf, 1 << 16)
    out = {}
    for line in buf.value.decode().splitlines():
        name, ms, n = line.split()
        out[name] = {'ms': float(ms), 'count': int(n)}
    return out
