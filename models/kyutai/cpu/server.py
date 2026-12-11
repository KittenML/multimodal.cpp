"""Multimodal.cpp Kyutai CPU engine server.

Same HTTP contract, request semantics and per-request seeding as the board's vendor reference
adapter (adapters_native/kyutai_reference.py), so the Phase-1 harness and runner apply unchanged.
Differences, all exact-math or scheduling only:
  * backbone + depformer run in the C++ core on bf16-stored weights with fp32 arithmetic;
  * Mimi decode runs on its own thread, pipelined with the next LM step (MM_MIMI_PIPELINE=1).
"""
from __future__ import annotations

import argparse
import os
import queue
import sys
import threading
from pathlib import Path

HERE = Path(__file__).resolve().parent


def build_backend(assets, source):
    import torch
    from adapters.worker import pcm16
    from adapters_native.kyutai_reference import Backend as Reference
    sys.path.insert(0, str(HERE))
    import engine as mm_engine

    class Backend(Reference):
        generation_mode = "upstream_codec_frame_streaming"

        def __init__(self):
            super().__init__(assets, 'cpu', 'float32')
            self.engine = mm_engine.HybridEngine(self.tts, self.condition, free_fp32=True)
            self.pipeline = os.environ.get('MM_MIMI_PIPELINE', '1') == '1'
            rev_file = HERE / 'REVISION'
            rev = rev_file.read_text().strip() if rev_file.exists() else 'unknown'
            self.identity.update({
                "engine": "multimodal_kyutai_cpu_hybrid",
                "multimodal_revision": rev,
                "dtype": "torch.float32",
                "weight_storage": "checkpoint bf16 kept as bf16 and widened to fp32 in registers (exact); fp32 arithmetic",
                "precision_tier": "X (reference CPU dtype: fp32 arithmetic on the checkpoint's exact weights)",
                "lm_threads": os.environ.get('MM_LM_THREADS'), "lm_cpus": os.environ.get('MM_LM_CPUS'),
                "torch_threads": torch.get_num_threads(), "mimi_pipeline": self.pipeline,
            })

        def chunks(self, spec, cancelled):
            if not self.pipeline:
                yield from super().chunks(spec, cancelled)
                return
            output = queue.Queue(maxsize=8)
            frames = queue.Queue()
            stopping = threading.Event()

            def send(kind, value):
                while not cancelled.is_set() and not stopping.is_set():
                    try:
                        output.put((kind, value), timeout=0.05)
                        return
                    except queue.Full:
                        continue
                raise InterruptedError("request cancelled")

            def decode_loop(errors):
                try:
                    with torch.no_grad():
                        while True:
                            item = frames.get()
                            if item is None:
                                return
                            pcm = self.tts.mimi.decode(item)[0, 0]
                            send("audio", pcm16(pcm))
                except Exception as error:  # surfaced by generate()
                    errors.append(error)

            def generate():
                index = 0
                errors = []

                def on_frame(frame):
                    nonlocal index
                    if cancelled.is_set() or stopping.is_set() or errors:
                        raise InterruptedError("request cancelled")
                    index += 1
                    if index <= self.tts.delay_steps:
                        return
                    if not (frame != -1).all():
                        raise RuntimeError("invalid upstream frame")
                    frames.put(frame[:, 1:, :].clone())

                try:
                    torch.manual_seed(spec["seed"])
                    entries = self.tts.prepare_script([spec["text"]], padding_between=spec["settings"]["padding_between"])
                    with torch.no_grad(), self.tts.mimi.streaming(1):
                        decoder = threading.Thread(target=decode_loop, args=(errors,), name="vc-mimi")
                        decoder.start()
                        try:
                            result = self.tts.generate([entries], [self.condition], on_frame=on_frame)
                        finally:
                            frames.put(None)
                            decoder.join()
                    if errors:
                        raise errors[0]
                    if any(step is None for step in result.end_steps):
                        raise RuntimeError("upstream generation limit truncated speech")
                    send("done", None)
                except Exception as error:
                    if not cancelled.is_set() and not stopping.is_set():
                        send("error", error)

            thread = threading.Thread(target=generate, name="vc-kyutai-generation")
            thread.start()
            try:
                while not cancelled.is_set():
                    try:
                        kind, value = output.get(timeout=0.05)
                    except queue.Empty:
                        continue
                    if kind == "done":
                        return
                    if kind == "error":
                        raise value
                    yield value
            finally:
                stopping.set()
                thread.join()

    return Backend()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--assets", required=True)
    p.add_argument("--source", required=True)
    p.add_argument("--board", default="reference")
    p.add_argument("--port", type=int, default=8093)
    p.add_argument("--torch-threads", type=int, default=int(os.environ.get('MM_TORCH_THREADS', '1')))
    p.add_argument("--batch", type=int, default=int(os.environ.get('MM_MAX_BATCH', '0')),
                   help="0 = serialized hybrid (B=1); N>0 = continuous batching with up to N rows")
    a = p.parse_args()
    os.environ["HF_HUB_OFFLINE"] = "1"
    sys.path.insert(0, a.board)
    import torch
    torch.set_num_threads(a.torch_threads)
    from adapters_native.provenance import packages, verify_source
    source = verify_source(a.source, "kyutai")
    import moshi
    if not Path(moshi.__file__).resolve().is_relative_to(source / "moshi"):
        raise ValueError("moshi import does not resolve to the pinned checkout")
    from aiohttp import web
    from adapters.worker import create_app
    if a.batch > 0:
        sys.path.insert(0, str(HERE))
        import batched
        backend = batched.build_batched_backend(a.assets, a.batch)
        app = make_batching_app(backend, a.batch)
    else:
        backend = build_backend(a.assets, a.source)
        app = create_app(backend)
    backend.identity["packages"] = packages()
    web.run_app(app, host="127.0.0.1", port=a.port, handler_cancellation=True)


def make_batching_app(backend, max_batch):
    """The board's HTTP worker with its single model lock replaced by a max_batch-slot semaphore."""
    import asyncio
    from aiohttp import web
    from adapters.worker import SerialWorker

    class BatchingWorker(SerialWorker):
        def __init__(self, backend):
            super().__init__(backend)
            self.lock = asyncio.Semaphore(max_batch)

        async def identity(self, request):
            response = await super().identity(request)
            import json
            body = json.loads(response.body)
            body.update(concurrency_mode=f"continuous_batching_max_{max_batch}", model_instances=1)
            return web.json_response(body)

    worker = BatchingWorker(backend)
    app = web.Application(client_max_size=1 << 20)
    app.router.add_get("/health", worker.health)
    app.router.add_get("/identity", worker.identity)
    app.router.add_get("/v1/models", worker.models)
    app.router.add_get("/metrics", worker.metrics)
    app.router.add_post("/v1/audio/speech", worker.speech)
    return app


if __name__ == "__main__":
    main()
