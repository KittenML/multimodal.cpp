#!/usr/bin/env python3
"""Multimodal.cpp Whisper CPU engine behind the board's ASR HTTP front end (asr/worker.py make_app).

The board front end, queue and request schema are reused unchanged, so client timing is symmetric with the
CT2 / OpenAI arms. All application workers share ONE native engine: the native conductor serialises the
encoder on the full thread pool (and batches decoders when enabled).

  PYTHONPATH=reference/board python board_server.py --lib libvcw_whisper.so --model m.vcw --cpus 0,1,2,3,4 \
      --workers 4 --port 8010
"""
import argparse
import ctypes
import hashlib
import json
import os
import time
from pathlib import Path

import numpy as np
from aiohttp import web

from asr.worker import make_app


class Stats(ctypes.Structure):
    _fields_ = [("mel_ms", ctypes.c_double), ("encode_ms", ctypes.c_double), ("decode_ms", ctypes.c_double),
                ("total_ms", ctypes.c_double), ("queue_ms", ctypes.c_double), ("segments", ctypes.c_int),
                ("decode_steps", ctypes.c_int), ("tokens", ctypes.c_int), ("batch_peak", ctypes.c_int)]


class Engine:
    def __init__(self, lib, model, cpus):
        self.lib = ctypes.CDLL(lib)
        self.lib.vcw_create.restype = ctypes.c_void_p
        self.lib.vcw_create.argtypes = [ctypes.c_char_p, ctypes.c_char_p]
        self.lib.vcw_transcribe.restype = ctypes.c_int
        self.lib.vcw_transcribe.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_float), ctypes.c_int,
                                            ctypes.c_char_p, ctypes.c_int, ctypes.POINTER(Stats)]
        self.h = self.lib.vcw_create(model.encode(), cpus.encode())
        if not self.h:
            raise RuntimeError("vcw_create failed")

    def transcribe(self, audio):
        audio = np.ascontiguousarray(audio, dtype=np.float32)
        cap = 1 << 16
        buf = ctypes.create_string_buffer(cap)
        st = Stats()
        n = self.lib.vcw_transcribe(self.h, audio.ctypes.data_as(ctypes.POINTER(ctypes.c_float)), len(audio), buf, cap,
                                    ctypes.byref(st))
        if n < 0:
            raise RuntimeError("vcw_transcribe failed")
        if n > cap:
            raise RuntimeError("transcript longer than buffer")
        return buf.raw[:n].decode("utf-8", errors="replace"), st


class MultimodalBackend:
    def __init__(self, engine, identity):
        self.engine = engine
        self.identity = dict(identity)

    def infer_batch(self, pcms):
        out = []
        for pcm in pcms:
            audio = np.frombuffer(pcm, dtype="<i2").astype(np.float32) / 32768
            text, st = self.engine.transcribe(audio)
            out.append({"text": text, "language": "en", "segments": None,
                        "engine_stats": {"queue_ms": st.queue_ms, "mel_ms": st.mel_ms, "encode_ms": st.encode_ms,
                                         "decode_ms": st.decode_ms, "total_ms": st.total_ms,
                                         "decode_steps": st.decode_steps, "tokens": st.tokens}})
        return out


def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lib", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--cpus", required=True)
    ap.add_argument("--workers", type=int, default=4, help="front-end slots; all share one native engine")
    ap.add_argument("--queue-limit", type=int, default=256)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8010)
    ap.add_argument("--commit", default=os.environ.get("VCW_COMMIT", "unknown"))
    a = ap.parse_args()
    t0 = time.perf_counter()
    eng = Engine(a.lib, a.model, a.cpus)
    load_s = time.perf_counter() - t0
    identity = {"engine": "multimodal-whisper-cpu", "engine_commit": a.commit, "checkpoint_family": "openai/whisper-large-v3-turbo",
                "model_pack_sha256": sha256(a.model), "lib_sha256": sha256(a.lib), "numerics": "T0: fp16-stored weights widened exactly, FP32 math",
                "compute_cpus": a.cpus, "env": {k: v for k, v in os.environ.items() if k.startswith("VCW_")},
                "decoder": {"language": "en", "task": "transcribe", "beam_size": 5, "temperature": 0.0,
                            "condition_on_previous_text": False, "temperature_fallback": False,
                            "without_timestamps": True, "vad": False},
                "load_seconds_engine_timed": load_s, "policy": "one native engine; conductor serialises encoder on the pool"}
    backends = [MultimodalBackend(eng, identity) for _ in range(a.workers)]
    print(json.dumps({"event": "models_loaded", "effective": identity}), flush=True)
    app = make_app(backends, batch_size=1, wait_ms=0, queue_limit=a.queue_limit)
    web.run_app(app, host=a.host, port=a.port, access_log=None, handler_cancellation=True)


if __name__ == "__main__":
    main()
