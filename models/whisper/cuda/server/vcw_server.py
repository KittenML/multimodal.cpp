"""Board-compatible HTTP front for the Multimodal.cpp Whisper engine.

Reuses the board's own aiohttp surface (asr.worker.make_app: same multipart parsing, WAV checks,
queue, /health, /metrics), so the HTTP path is identical to the competitor arms; only the backend
differs. One engine process owns the GPU; `--clients` worker threads block inside vcw_transcribe
(ctypes releases the GIL) while the engine batches them on the device.
Run: python -I vcw_server.py --board work/board --lib libvcw.so --model work/vcw/pack --port 8000
"""
import argparse
import ctypes
import json
import struct
import sys
import time
from pathlib import Path


class Stats(ctypes.Structure):
    _fields_ = [("queue_ms", ctypes.c_double), ("encode_ms", ctypes.c_double), ("decode_ms", ctypes.c_double),
                ("total_ms", ctypes.c_double), ("enc_batch", ctypes.c_int), ("steps", ctypes.c_int),
                ("n_tokens", ctypes.c_int), ("slot", ctypes.c_int)]


class Config(ctypes.Structure):
    _fields_ = [("max_slots", ctypes.c_int), ("max_enc_batch", ctypes.c_int), ("use_graphs", ctypes.c_int),
                ("device", ctypes.c_int)]


def load_vocab(path):
    data = Path(path).read_bytes()
    (n,), off, out = struct.unpack_from("<I", data, 0), 4, []
    for _ in range(n):
        (k,) = struct.unpack_from("<I", data, off); off += 4
        out.append(data[off:off + k]); off += k
    return out


class Engine:
    def __init__(self, lib_path, model_dir, max_slots, max_enc_batch, graphs, device=0):
        self.lib = ctypes.CDLL(str(lib_path))
        self.lib.vcw_create.restype = ctypes.c_void_p
        self.lib.vcw_create.argtypes = [ctypes.c_char_p, ctypes.POINTER(Config), ctypes.c_char_p, ctypes.c_int]
        self.lib.vcw_transcribe.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_int16), ctypes.c_int,
                                            ctypes.POINTER(ctypes.c_int32), ctypes.c_int, ctypes.POINTER(Stats)]
        self.lib.vcw_debug_mel.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_int16), ctypes.c_int, ctypes.c_void_p]
        self.lib.vcw_debug_encoder.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_int16), ctypes.c_int, ctypes.c_void_p]
        cfg = Config(max_slots, max_enc_batch, 1 if graphs else 0, device)
        err = ctypes.create_string_buffer(512)
        self.handle = self.lib.vcw_create(str(model_dir).encode(), ctypes.byref(cfg), err, 512)
        if not self.handle:
            raise RuntimeError("vcw_create failed: " + err.value.decode(errors="replace"))
        meta = json.loads((Path(model_dir) / "meta.json").read_text())
        self.ts_begin = meta["timestamp_begin"]
        self.vocab = load_vocab(Path(model_dir) / "vocab.bin")
        self.meta = meta

    def transcribe_pcm(self, pcm_bytes):
        n = len(pcm_bytes) // 2
        buf = (ctypes.c_int16 * n).from_buffer_copy(pcm_bytes)
        toks = (ctypes.c_int32 * 512)()
        st = Stats()
        k = self.lib.vcw_transcribe(self.handle, buf, n, toks, 512, ctypes.byref(st))
        if k < 0:
            raise RuntimeError(f"vcw_transcribe error {k}")
        ids = list(toks[:k])
        # transcribe(): text = tokenizer.decode(all_tokens) (ids >= timestamp_begin dropped, utf-8 'replace').
        text = b"".join(self.vocab[t] for t in ids if t < self.ts_begin).decode("utf-8", errors="replace")
        return text, ids, st


class MultimodalBackend:
    def __init__(self, engine, identity):
        self.engine, self.identity = engine, identity

    def infer_batch(self, pcms):
        out = []
        for pcm in pcms:
            text, ids, st = self.engine.transcribe_pcm(pcm)
            out.append({"text": text, "language": "en",
                        "segments": [{"start": 0.0, "end": len(pcm) / 2 / 16000, "text": text}],
                        "engine_stats": {"queue_ms": st.queue_ms, "encode_ms": st.encode_ms, "decode_ms": st.decode_ms,
                                         "total_ms": st.total_ms, "enc_batch": st.enc_batch, "steps": st.steps}})
        return out


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--board", required=True, help="board repo root (provides the asr package)")
    ap.add_argument("--lib", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--max-slots", type=int, default=32)
    ap.add_argument("--max-enc-batch", type=int, default=4)
    ap.add_argument("--no-graphs", action="store_true")
    ap.add_argument("--clients", type=int, default=64, help="handler threads that may block in the engine")
    ap.add_argument("--queue-limit", type=int, default=256)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8000)
    a = ap.parse_args()
    sys.path.insert(0, str(Path(a.board).resolve()))
    from aiohttp import web
    from asr.worker import make_app
    t0 = time.perf_counter()
    eng = Engine(a.lib, a.model, a.max_slots, a.max_enc_batch, not a.no_graphs)
    load_s = time.perf_counter() - t0
    m = eng.meta
    identity = {"engine": "multimodal-whisper", "checkpoint_family": "openai/whisper-large-v3-turbo",
                "checkpoint_sha256": m["checkpoint_sha256"], "weight_mode": "fp16-norm-fp32 (T0)",
                "numerics": "fp16 weights; fp16 GEMM inputs, fp32 accumulate (cuBLASLt, no fp16 split-K reduction); "
                            "fp32 LayerNorm/softmax/log_softmax; FA2 encoder attention",
                "policy": "one process, one weight copy; batched encoder; continuous-batched beam decode; "
                          "GPU beam search; CUDA graph per row bucket",
                "continuous_batching": True, "cross_request_batching": True, "streaming": "NOT SUPPORTED",
                "decoder": {"language": "en", "task": "transcribe", "beam_size": 5, "temperature": 0.0,
                            "condition_on_previous_text": False, "temperature_fallback": False,
                            "without_timestamps": True, "vad": False, "max_audio_s": 30},
                "max_slots": a.max_slots, "max_enc_batch": a.max_enc_batch, "cuda_graphs": not a.no_graphs,
                "load_seconds_engine_timed": load_s}
    print(json.dumps({"event": "models_loaded", "effective": identity}), flush=True)
    backend = MultimodalBackend(eng, identity)
    app = make_app([backend] * a.clients, batch_size=1, wait_ms=0, queue_limit=a.queue_limit)
    web.run_app(app, host=a.host, port=a.port, access_log=None, handler_cancellation=True)


if __name__ == "__main__":
    main()
