#!/usr/bin/env python3
"""HTTP adapter for the Multimodal.cpp IndicConformer CPU engine.

Serves /v1/audio/transcriptions, /health and /metrics with the board's own asr.worker.make_app,
the same aiohttp front the vendor arm (indic.worker) uses, so both arms share one HTTP path and
one client. Inference runs in the C++ library (ctypes releases the GIL for the call).
N application workers share ONE engine (one weight copy); each worker thread calls it
concurrently. Run from the board repository root so `asr` imports resolve:

  python mm_indic_server.py --lib build/libmm_indic.so --assets assets/indic --decoding ctc \
      --encoder-threads 5 --workers 1 --warmup-wav W.wav --port 8097
"""
import argparse
import ctypes
import json
import os
from pathlib import Path
import platform
import sys
import time

from aiohttp import web


class Config(ctypes.Structure):
    _fields_ = [("assets_dir", ctypes.c_char_p), ("encoder_path", ctypes.c_char_p),
                ("language", ctypes.c_char_p), ("decoding", ctypes.c_int),
                ("encoder_threads", ctypes.c_int), ("small_threads", ctypes.c_int),
                ("allow_spinning", ctypes.c_int), ("rnnt_cache", ctypes.c_int), ("frontend", ctypes.c_int),
                ("decoder_threads", ctypes.c_int), ("thread_cores", ctypes.c_char_p), ("ctc_fast", ctypes.c_int),
                ("joint_block", ctypes.c_int), ("guard_margin", ctypes.c_float), ("global_pool", ctypes.c_int),
                # Appended configuration fields from mm_indic.h.
                ("global_pool_affinity", ctypes.c_char_p), ("global_spin", ctypes.c_int)]
NSTATS = 16


class Engine:
    def __init__(self, lib_path, cfg):
        self.lib = ctypes.CDLL(str(lib_path))
        self.lib.mm_indic_create.restype = ctypes.c_void_p
        self.lib.mm_indic_create.argtypes = [ctypes.POINTER(Config)]
        self.lib.mm_indic_last_error.restype = ctypes.c_char_p
        self.lib.mm_indic_last_error.argtypes = [ctypes.c_void_p]
        self.lib.mm_indic_transcribe_pcm16.restype = ctypes.c_int
        self.lib.mm_indic_transcribe_pcm16.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t,
                                                        ctypes.c_char_p, ctypes.c_size_t,
                                                        ctypes.POINTER(ctypes.c_double)]
        self.cfg = cfg
        self.handle = self.lib.mm_indic_create(ctypes.byref(cfg))
        if not self.handle:
            raise RuntimeError("mm_indic_create failed: " + self.lib.mm_indic_last_error(None).decode())

    def transcribe(self, pcm):
        n = len(pcm) // 2
        buf = ctypes.create_string_buffer(1 << 16)
        stats = (ctypes.c_double * NSTATS)()
        r = self.lib.mm_indic_transcribe_pcm16(self.handle, pcm, n, buf, len(buf), stats)
        if r < 0:
            raise RuntimeError("mm_indic_transcribe failed: " + self.lib.mm_indic_last_error(self.handle).decode())
        return buf.value.decode("utf-8"), list(stats)


class Backend:
    """One application worker; many workers share one Engine."""

    def __init__(self, engine, identity, stats_log=None):
        self.engine, self.identity, self.stats_log = engine, identity, stats_log

    def infer_batch(self, pcms):
        if len(pcms) != 1:
            raise ValueError("one recording per call")
        t0 = time.perf_counter()
        text, st = self.engine.transcribe(pcms[0])
        if self.stats_log is not None:
            self.stats_log.write(json.dumps({"t": time.time(), "wall_ms": (time.perf_counter() - t0) * 1e3,
                                             "samples": len(pcms[0]) // 2, "fe_ms": st[0], "enc_ms": st[1],
                                             "dec_ms": st[2], "total_ms": st[3], "T": st[4], "dec_runs": st[5],
                                             "steps": st[6], "tokens": st[7], "pred_ms": st[8], "joint_ms": st[9],
                                             "head_ms": st[10], "fallbacks": st[11], "joint_runs": st[12]}) + "\n")
            self.stats_log.flush()
        return [{"text": text, "language": "hi", "segments": None}]


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--lib", type=Path, required=True)
    ap.add_argument("--assets", type=Path, required=True)
    ap.add_argument("--encoder", type=Path)
    ap.add_argument("--decoding", choices=["ctc", "rnnt"], required=True)
    ap.add_argument("--encoder-threads", type=int, default=5)
    ap.add_argument("--small-threads", type=int, default=1)
    ap.add_argument("--no-spin", action="store_true")
    ap.add_argument("--no-rnnt-cache", action="store_true")
    ap.add_argument("--decoder-threads", type=int, default=0)
    ap.add_argument("--thread-cores", default="", help="caller core, then encoder intra-op thread cores")
    ap.add_argument("--ctc-fast", action="store_true")
    ap.add_argument("--joint-block", type=int, default=1)
    ap.add_argument("--guard-margin", type=float, default=1e-3)
    ap.add_argument("--global-pool", type=int, default=0, help="shared ORT pool threads for all sessions/requests")
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--warmup-wav", type=Path, required=True)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8097)
    ap.add_argument("--label", default="multimodal-indic")
    ap.add_argument("--stats-log", type=Path, help="append per-request engine stage times (JSONL)")
    a = ap.parse_args()
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    sys.path.insert(0, os.getcwd())
    from asr.worker import make_app, pcm_from_wav  # board front, unchanged
    from asr.common import file_hash
    cfg = Config(str(a.assets).encode(), str(a.encoder).encode() if a.encoder else None, b"hi",
                 1 if a.decoding == "rnnt" else 0, a.encoder_threads, a.small_threads,
                 0 if a.no_spin else 1, 0 if a.no_rnnt_cache else 1, 0, a.decoder_threads,
                 a.thread_cores.encode() if a.thread_cores else None, 1 if a.ctc_fast else 0,
                 a.joint_block, a.guard_margin, a.global_pool, None, 0 if a.no_spin else 1)
    engine = Engine(a.lib, cfg)
    identity = {"engine": "multimodal-indic-cpu-" + a.decoding, "label": a.label, "device": "cpu",
                "decoding": a.decoding, "language": "hi", "ort_intra_threads": a.encoder_threads,
                "small_session_threads": a.small_threads, "allow_spinning": not a.no_spin,
                "rnnt_cache": not a.no_rnnt_cache, "workers_sharing_one_engine": a.workers,
                "decoder_threads": a.decoder_threads, "thread_cores": a.thread_cores, "ctc_fast": a.ctc_fast,
                "joint_block": a.joint_block, "guard_margin": a.guard_margin, "global_pool": a.global_pool,
                "encoder_graph": str(a.encoder) if a.encoder else "assets/encoder.onnx",
                "encoder_sha256": file_hash(a.encoder) if a.encoder else None,
                "lib_sha256": file_hash(a.lib), "frontend": "native C++ NeMo filterbank (FP32)",
                "numerics": "FP32; vendor ONNX graphs on ORT CPU EP (MLAS)",
                "continuous_batching": False, "cross_request_batching": False, "streaming": "NOT SUPPORTED",
                "platform": platform.platform(), "response_cache": False}
    pcm, _ = pcm_from_wav(a.warmup_wav.read_bytes())
    engine.transcribe(pcm)  # excluded from all client timers
    log = open(a.stats_log, "a") if a.stats_log else None
    backends = [Backend(engine, identity, log) for _ in range(a.workers)]
    app = make_app(backends, queue_limit=256, model_id="ai4bharat/indic-conformer-600m-multilingual",
                   language="hi")
    web.run_app(app, host=a.host, port=a.port, handler_cancellation=True, access_log=None)


if __name__ == "__main__":
    main()
