"""HTTP front end for the Kyutai step program.

POST /v1/audio/speech streams raw PCM16 (response_format "pcm", the moshi-server wire format of
the board) or NDJSON. Requests beyond the slot count wait in a FIFO queue (bounded by
--max-pending, then 429), so a burst never sees "no free channels" errors.
Seeds are not applied per request (the sampler uses the device RNG stream), and /identity says so.
"""
from __future__ import annotations

import argparse
import asyncio
import base64
import hashlib
import json
import os
import threading
import time
from pathlib import Path

FIXED = {"voice": "expresso/ex03-ex01_happy_001_channel1_334s.wav", "n_q": 32, "temperature": 0.6,
         "cfg_coef": 2.0, "padding_between": 1, "initial_padding": 2, "max_padding": 8,
         "final_padding": 4, "padding_bonus": 0.0}


def load(assets: Path, device: str, dtype: str):
    import torch
    from moshi.models import loaders
    from moshi.models.tts import TTSModel
    pins = json.loads((assets / "assets.json").read_text()) if (assets / "assets.json").exists() else {}
    model_dir = assets / "model"
    cfg = json.loads((model_dir / "config.json").read_text())
    info = loaders.CheckpointInfo.from_hf_repo(
        "kyutai/tts-1.6b-en_fr", revision="f65439609986c392cb12df63938abcc550c3fb15",
        config_path=str(model_dir / "config.json"),
        moshi_weights=str(model_dir / cfg["moshi_name"]),
        mimi_weights=str(model_dir / cfg["mimi_name"]),
        tokenizer=str(model_dir / cfg["tokenizer_name"]))
    tts = TTSModel.from_checkpoint_info(
        info, n_q=FIXED["n_q"], temp=FIXED["temperature"], device=device, dtype=getattr(torch, dtype),
        initial_padding=FIXED["initial_padding"], max_padding=FIXED["max_padding"],
        final_padding=FIXED["final_padding"], padding_bonus=FIXED["padding_bonus"])
    assert tts.valid_cfg_conditionings, "expected the CFG-distilled checkpoint"
    voice = assets / "voices" / "expresso/ex03-ex01_happy_001_channel1_334s.wav.1e68beda\x40240.safetensors"
    condition = tts.make_condition_attributes([voice], cfg_coef=FIXED["cfg_coef"])
    return tts, condition, pins


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--assets", default="assets/kyutai")
    p.add_argument("--port", type=int, default=8095)
    p.add_argument("--b-max", type=int, default=64)
    p.add_argument("--buckets", default="1,2,4,8,16,32,64")
    p.add_argument("--mimi-tiers", default="1,4,16,64")
    p.add_argument("--max-pending", type=int, default=1024)
    p.add_argument("--no-graphs", action="store_true")
    p.add_argument("--overlap-mimi", type=int, default=1)
    p.add_argument("--lead-policy", type=int, default=1)
    p.add_argument("--lead-slack-s", type=float, default=0.4)
    p.add_argument("--lead-max-k", type=int, default=2)
    p.add_argument("--lead-rtf-cap", type=float, default=0.6)
    a = p.parse_args()
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    import torch
    from aiohttp import web
    from .engine import KyutaiEngine

    t0 = time.perf_counter()
    tts, condition, pins = load(Path(a.assets), "cuda", "bfloat16")
    engine = KyutaiEngine(tts, condition, b_max=a.b_max,
                          buckets=[int(x) for x in a.buckets.split(",")],
                          mimi_tiers=[int(x) for x in a.mimi_tiers.split(",")],
                          use_graphs=not a.no_graphs, overlap_mimi=bool(a.overlap_mimi),
                          lead_policy=bool(a.lead_policy), lead_slack_s=a.lead_slack_s,
                          lead_max_k=a.lead_max_k, lead_rtf_cap=a.lead_rtf_cap)
    engine.capture()
    ready_s = time.perf_counter() - t0
    version_file = Path(__file__).resolve().parent.parent / "VERSION"
    commit = version_file.read_text().strip() if version_file.exists() else "unknown"
    identity = {"model": "kyutai/tts-1.6b-en_fr", "model_revision": "f65439609986c392cb12df63938abcc550c3fb15",
                "engine": "multimodal-kyutai-proto", "engine_version": commit,
                "dtype": "torch.bfloat16", "mimi_dtype": "torch.float32", "quant": "none",
                "precision_tier": "X (bf16 like the reference)",
                "seed_policy": "not applied per request (device RNG stream)", "seed_applied": False,
                "b_max": a.b_max, "buckets": a.buckets, "mimi_tiers": a.mimi_tiers,
                "cuda_graphs": not a.no_graphs, "settings": FIXED, "ready_s": round(ready_s, 2),
                "overlap_mimi": bool(a.overlap_mimi), "lead_policy": bool(a.lead_policy),
                "lead_slack_s": a.lead_slack_s, "lead_max_k": a.lead_max_k, "lead_rtf_cap": a.lead_rtf_cap,
                "torch_version": torch.__version__,
                "matmul_tf32_flag": torch.backends.cuda.matmul.allow_tf32,
                "cudnn_tf32_flag": torch.backends.cudnn.allow_tf32,
                "nvidia_tf32_override": os.environ.get("NVIDIA_TF32_OVERRIDE")}
    worker = threading.Thread(target=engine.loop, name="kyutai-engine", daemon=True)
    worker.start()
    counters = {"pending": 0, "completed": 0, "failed": 0}

    async def health(request):
        return web.json_response({"status": "ready", "active": len(engine.rows),
                                  "queued": len(engine.pending)})

    async def ident(request):
        return web.json_response({**identity, "sample_rate": 24000, "channels": 1,
                                  "encoding": "pcm_s16le", "output_cache": False})

    async def metrics(request):
        return web.json_response({**counters, "stats": dict(engine.stats)})

    async def speech(request):
        try:
            body = await request.json()
            if body.get("model") != identity["model"]:
                raise ValueError("model does not match the loaded model")
            text = body.get("input")
            if not isinstance(text, str) or not text.strip() or len(text) > 100_000:
                raise ValueError("input must be nonempty text")
            settings = dict(body.get("settings") or {})
            for key in ("voice",):
                if key in body:
                    settings[key] = body[key]
            for key in ("model_revision", "dtype", "quant", "engine_version"):
                settings.pop(key, None)
            if any(k not in FIXED or v != FIXED[k] for k, v in settings.items()):
                raise ValueError("settings must match the fixed Kyutai recipe")
            fmt = body.get("response_format", "pcm")
            if fmt not in ("pcm", "ndjson"):
                raise ValueError("response_format must be pcm or ndjson")
        except (ValueError, TypeError, json.JSONDecodeError) as error:
            return web.json_response({"error": {"message": str(error)}}, status=400)
        if counters["pending"] >= a.max_pending:
            return web.json_response({"error": {"message": "queue full"}}, status=429,
                                     headers={"Retry-After": "1"})
        counters["pending"] += 1
        loop = asyncio.get_running_loop()
        out: asyncio.Queue = asyncio.Queue()

        def sink(kind, payload):
            loop.call_soon_threadsafe(out.put_nowait, (kind, payload))

        entries = await asyncio.to_thread(tts.prepare_script, [text], padding_between=FIXED["padding_between"])
        rid = engine.submit(entries, sink)
        response = web.StreamResponse(headers={
            "Content-Type": "audio/pcm" if fmt == "pcm" else "application/x-ndjson",
            "Cache-Control": "no-store"})
        frames = 0
        digest = hashlib.sha256()
        ok = False
        try:
            await response.prepare(request)
            if fmt == "ndjson":
                await response.write((json.dumps({"type": "metadata", "sample_rate": 24000, "channels": 1,
                                                   "encoding": "pcm_s16le"}) + "\n").encode())
            while True:
                kind, payload = await out.get()
                if kind == "audio":
                    frames += len(payload) // 2
                    digest.update(payload)
                    if fmt == "pcm":
                        await response.write(payload)
                    else:
                        await response.write((json.dumps({"type": "audio", "pcm_b64": base64.b64encode(payload).decode()}) + "\n").encode())
                elif kind == "done":
                    ok = frames > 0
                    break
                else:
                    break
            if ok and fmt == "ndjson":
                await response.write((json.dumps({"type": "final", "sample_count": frames,
                                                  "pcm_sha256": digest.hexdigest(), "cache": [],
                                                  "effective": {**identity, **FIXED}}) + "\n").encode())
            if ok:
                await response.write_eof()
                counters["completed"] += 1
            else:
                counters["failed"] += 1
                response.force_close()
                if request.transport:
                    request.transport.close()
            return response
        except (ConnectionError, asyncio.CancelledError):
            engine.cancel(rid)
            counters["failed"] += 1
            raise
        finally:
            counters["pending"] -= 1

    app = web.Application(client_max_size=1 << 20)
    app.router.add_get("/health", health)
    app.router.add_get("/identity", ident)
    app.router.add_get("/metrics", metrics)
    app.router.add_post("/v1/audio/speech", speech)
    print(f"ready in {ready_s:.1f}s on 127.0.0.1:{a.port}", flush=True)
    web.run_app(app, host="127.0.0.1", port=a.port, handler_cancellation=True, print=None)


if __name__ == "__main__":
    main()
