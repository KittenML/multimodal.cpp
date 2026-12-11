"""HTTP server for Chatterbox Turbo on the native T3 engine (VC-hybrid-v0), speaking the board's worker contract.

Same routes, request validation, NDJSON/PCM/WAV framing and PCM16 conversion as the board's reference worker
(adapters/worker.py, imported unchanged); the only differences are that requests are not serialised behind one
lock (the engine batches them) and the default thread pool is large enough for every in-flight request.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent


def git_rev():
    try:
        return subprocess.check_output(["git", "-C", str(HERE), "rev-parse", "HEAD"], text=True).strip()
    except Exception:  # noqa: BLE001
        return (HERE / "REVISION").read_text().strip() if (HERE / "REVISION").exists() else "unknown"


class VCBackend:
    generation_mode = "buffered_native_t3"
    completion_detection = "native T3 stop token or 1001-token cap (as the reference loop); render after"

    def __init__(self, ref, pipeline, rev):
        self.ref = ref  # board Turbo adapter backend (settings validation, identity, model)
        self.pipeline = pipeline
        self.sample_rate = ref.sample_rate
        self.identity = dict(ref.identity)
        self.identity.update(engine="multimodal turbo VC-hybrid-v0", engine_source_revision=rev,
                             render_workers=pipeline.__dict__.get("procs") and len(pipeline.procs) or 0,
                             t3="native FP32 continuous batching, shared voice-prefix KV, graph per bucket, device sampler (Philox)",
                             render="reference S3Gen (FP32) + reference Perth watermark, unchanged",
                             model_instances=1)

    def settings(self, requested):
        return self.ref.settings(requested)

    def chunks(self, request, cancelled):
        from adapters.worker import pcm16
        req = self.pipeline.submit(request["text"], request["seed"], request["settings"])
        while not req.event.wait(0.05):
            if cancelled.is_set():
                return  # the request finishes in the engine; its output is dropped
        if req.error:
            raise RuntimeError(req.error)
        if not cancelled.is_set():
            yield pcm16(req.wav)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--board", required=True, help="board checkout (adapters/ is imported from it)")
    ap.add_argument("--assets", type=Path, required=True)
    ap.add_argument("--lib", required=True)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--max-slots", type=int, default=64)
    ap.add_argument("--max-pending", type=int, default=512)
    ap.add_argument("--watermark-workers", type=int, default=4)
    ap.add_argument("--no-graphs", action="store_true")
    ap.add_argument("--render-workers", type=int, default=0, help="0: render in-process (one thread)")
    ap.add_argument("--max-suffix", type=int, default=1152)
    ap.add_argument("--kv-mb", type=int, default=2048, help="device bytes for the paged per-request KV pool")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8000)
    a = ap.parse_args()
    sys.path.insert(0, a.board)
    sys.path.insert(0, str(HERE))
    import torch
    from aiohttp import web
    from adapters import upstream, worker
    from mm_turbo import TurboPipeline

    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    ns = argparse.Namespace(backend="turbo", assets=a.assets, device="cuda", voice=None, language="en",
                            sano_g2p="espeak", threads=a.threads)
    ref = upstream.load_backend(ns)
    ref.model.t3.text_head.to("cpu")  # unused by Turbo inference; device memory is capped (about 5 GiB) on WSL nodes
    ref.model.ve.to("cpu")            # voice encoder: only for cloning, not the bundled voice
    torch.cuda.empty_cache()
    pipe = TurboPipeline(ref.model, a.lib, max_slots=a.max_slots, max_suffix=a.max_suffix, graphs=not a.no_graphs,
                         watermark_workers=a.watermark_workers, render_workers=a.render_workers, assets=a.assets,
                         kv_budget_mb=a.kv_mb)
    if a.render_workers > 0:  # the in-process S3Gen copy is unused: free its device memory
        ref.model.s3gen.to("cpu")
        torch.cuda.empty_cache()
    backend = VCBackend(ref, pipe, git_rev())

    class BatchedWorker(worker.SerialWorker):
        async def identity(self, request):
            resp = await super().identity(request)
            body = json.loads(resp.body)
            body.update(concurrency_mode="continuous_batching_native_t3", max_inflight=a.max_slots,
                        cancellation="dropped after engine completion")
            return web.json_response(body)

        async def metrics(self, request):
            resp = await super().metrics(request)
            body = json.loads(resp.body)
            body.update(pipe.stats)
            return web.json_response(body)

    w = BatchedWorker(backend, max_pending=a.max_pending)
    app = web.Application(client_max_size=1 << 20)

    async def on_startup(app):
        loop = asyncio.get_running_loop()
        loop.set_default_executor(ThreadPoolExecutor(max_workers=a.max_pending + 16))
        w.lock = asyncio.Semaphore(a.max_pending)  # no serialisation: the engine batches

    app.on_startup.append(on_startup)
    app.router.add_get("/health", w.health)
    app.router.add_get("/identity", w.identity)
    app.router.add_get("/v1/models", w.models)
    app.router.add_get("/metrics", w.metrics)
    app.router.add_post("/v1/audio/speech", w.speech)
    print(json.dumps({"event": "loaded", "identity": backend.identity}), flush=True)
    web.run_app(app, host=a.host, port=a.port, access_log=None, handler_cancellation=True)


if __name__ == "__main__":
    main()
