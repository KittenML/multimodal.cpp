"""ctypes binding for libmm_kokoro + the Kokoro front end (misaki via KPipeline(model=False)), mirroring
kokoro 0.9.4 KPipeline.infer/KModel.forward: ids = [0, vocab[p] for p in phonemes if known, 0],
style = pack[len(phonemes) - 1]."""
import ctypes, json, os
import numpy as np


class VCK:
    def __init__(self, lib, arch, weights, threads=1):
        self.lib = ctypes.CDLL(lib)
        L = self.lib
        L.vck_load.argtypes = [ctypes.c_char_p, ctypes.c_char_p, ctypes.c_int, ctypes.POINTER(ctypes.c_void_p)]
        L.vck_rng_new.restype = ctypes.c_void_p
        L.vck_rng_new.argtypes = [ctypes.c_uint64]
        L.vck_rng_free.argtypes = [ctypes.c_void_p]
        L.vck_synthesize.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_int32), ctypes.c_size_t,
                                     ctypes.POINTER(ctypes.c_float), ctypes.c_float, ctypes.c_void_p,
                                     ctypes.POINTER(ctypes.POINTER(ctypes.c_float)), ctypes.POINTER(ctypes.c_size_t)]
        L.vck_free.argtypes = [ctypes.c_void_p]
        L.vck_last_error.restype = ctypes.c_char_p
        L.vck_set_profile.argtypes = [ctypes.c_void_p, ctypes.c_int]
        L.vck_profile_dump.restype = ctypes.c_size_t
        L.vck_profile_dump.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_size_t, ctypes.c_int]
        L.vck_set_threads.argtypes = [ctypes.c_void_p, ctypes.c_int]
        self.h = ctypes.c_void_p()
        if L.vck_load(arch.encode(), weights.encode(), threads, ctypes.byref(self.h)):
            raise RuntimeError(L.vck_last_error().decode())

    def set_threads(self, t):
        self.lib.vck_set_threads(self.h, int(t))

    def rng(self, seed):
        return self.lib.vck_rng_new(seed)

    def free_rng(self, r):
        self.lib.vck_rng_free(r)

    def synth(self, ids, style, speed=1.0, rng=None):
        ids = np.ascontiguousarray(ids, dtype=np.int32)
        style = np.ascontiguousarray(style, dtype=np.float32).reshape(256)
        out = ctypes.POINTER(ctypes.c_float)()
        n = ctypes.c_size_t()
        rc = self.lib.vck_synthesize(self.h, ids.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)), len(ids),
                                     style.ctypes.data_as(ctypes.POINTER(ctypes.c_float)), speed, rng,
                                     ctypes.byref(out), ctypes.byref(n))
        if rc:
            raise RuntimeError(self.lib.vck_last_error().decode())
        a = np.ctypeslib.as_array(out, shape=(n.value,)).copy()
        self.lib.vck_free(out)
        return a

    def profile(self, on=True):
        self.lib.vck_set_profile(self.h, 1 if on else 0)

    def profile_dump(self, reset=True):
        n = self.lib.vck_profile_dump(self.h, None, 0, 0)
        buf = ctypes.create_string_buffer(n)
        self.lib.vck_profile_dump(self.h, buf, n, 1 if reset else 0)
        rows = []
        for line in buf.value.decode().splitlines():
            name, op, ms = line.split("\t")
            rows.append((name, op, float(ms)))
        return rows


class Frontend:
    """misaki G2P exactly as KPipeline does it (lang 'a'), returning per-segment (phonemes, ids, style)."""

    def __init__(self, assets):
        from kokoro import KPipeline
        import torch
        cfg = json.load(open(os.path.join(assets, "config.json")))
        self.vocab = cfg["vocab"]
        self.pipe = KPipeline(lang_code="a", repo_id="hexgrad/Kokoro-82M", model=False)
        self.pack = torch.load(os.path.join(assets, "voices", "af_heart.pt"), weights_only=True).numpy().reshape(-1, 256)

    def segments(self, text, speed=1.0):
        for r in self.pipe(text, voice=None, speed=speed):
            ps = r.phonemes
            ids = [0] + [self.vocab[p] for p in ps if self.vocab.get(p) is not None] + [0]
            yield ps, np.array(ids, dtype=np.int32), self.pack[len(ps) - 1]
