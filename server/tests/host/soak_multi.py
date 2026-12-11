#!/usr/bin/env python3
"""Soak with fault injection for one or more models in multimodal-server.

    soak_multi.py --server BIN --config CFG.json --out DIR --duration 3600 \
                  --load '{"kokoro": 1.0, "whisper-turbo": 1.0}' [--fixtures open-en.jsonl] [--port 8500]

Every model in --load gets a Poisson open loop at its rate (TTS: /v1/audio/speech streamed pcm; ASR:
/v1/audio/transcriptions with WAV clips the TTS models synthesised before the clock starts, or --asr-wavs).
Faults (all counted separately, never as errors):
  every 60 s   a client vanishes mid-request (TCP abort), rotating over the models
  every 300 s  a 15 s burst at 2x the model's rate, rotating (429s expected)
  every 120 s  a malformed request (bad JSON, unknown voice, oversized input, wrong content type) -> 4xx expected
  every 600 s  a slow reader (reads 1 byte/s) on a TTS model -> the server must cancel it (slow_reader/write stall)
Samples every 10 s: server RSS (/proc), GPU memory (nvidia-smi if present), /metrics in-flight/queue per model.
At the end: SIGTERM, drain, exit code. summary.json: per-model counts, latency percentiles, error rate (non-injected
5xx / transport errors over all non-injected requests), RSS slope after the first 15 min (MiB/h), GPU memory range.
"""
import argparse
import asyncio
import io
import json
import os
import random
import signal
import struct
import subprocess
import sys
import time
import urllib.error
import urllib.request
import wave
from pathlib import Path

import aiohttp

ap = argparse.ArgumentParser()
ap.add_argument("--server", required=True)
ap.add_argument("--config", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--duration", type=float, default=3600)
ap.add_argument("--load", required=True)
ap.add_argument("--fixtures", type=Path,
                default=Path(__file__).resolve().parents[3] / "tests/fixtures/speech/open-en.jsonl")
ap.add_argument("--asr-wavs", default="")
ap.add_argument("--port", type=int, default=8500)
ap.add_argument("--taskset", default="")
ap.add_argument("--voice", default="")
a = ap.parse_args()
OUT = Path(a.out)
OUT.mkdir(parents=True, exist_ok=True)
LOAD = json.loads(a.load)
FIX = [json.loads(l)["text"] for l in open(a.fixtures) if l.strip()]
URL = f"http://127.0.0.1:{a.port}"
cmd = ([*["taskset", "-c", a.taskset]] if a.taskset else []) + [a.server, "--config", a.config, "--port", str(a.port),
                                                                "--threads", "6"]
srv = subprocess.Popen(cmd, stdout=open(OUT / "server.log", "w"), stderr=subprocess.STDOUT)
t_boot = time.time()
for _ in range(2400):
    if srv.poll() is not None:
        sys.exit(f"server exited during load (rc {srv.returncode}); see {OUT / 'server.log'}")
    try:
        urllib.request.urlopen(URL + "/ready", timeout=1)
        break
    except Exception:
        time.sleep(0.25)
load_s = time.time() - t_boot
models = {m["id"]: m for m in json.loads(urllib.request.urlopen(URL + "/v1/models").read())["data"]}
KIND = {name: models[name].get("kind", "tts") for name in LOAD}
rows = open(OUT / "requests.jsonl", "w")
samples = open(OUT / "samples.jsonl", "w")
counter = {"i": 0}


def tts_body(model, i, text=None):
    b = {"model": model, "input": text or FIX[(i * 7) % len(FIX)], "response_format": "pcm", "seed": i}
    v = models[model].get("default_voice") or a.voice
    if v:
        b["voice"] = v
    return b


def make_asr_wavs():
    if a.asr_wavs:
        return [open(p, "rb").read() for p in a.asr_wavs.split(",")]
    tts = [m for m, k in KIND.items() if k == "tts"] or [m for m, x in models.items() if x.get("kind") == "tts"]
    if not tts:
        sys.exit("ASR load needs --asr-wavs or a TTS model to synthesise clips")
    clips = []
    for i in range(8):
        body = tts_body(tts[0], 10_000 + i)
        body["response_format"] = "wav"
        body["stream"] = False
        req = urllib.request.Request(URL + "/v1/audio/speech", data=json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json"})
        for attempt in range(30):  # 429 (admission) is possible while another client is busy: back off and retry
            try:
                clips.append(urllib.request.urlopen(req, timeout=120).read())
                break
            except urllib.error.HTTPError as e:
                if e.code != 429 or attempt == 29:
                    raise
                time.sleep(1.0)
    return clips


ASR_WAVS = make_asr_wavs() if any(k == "asr" for k in KIND.values()) else []


def write(row):
    rows.write(json.dumps(row) + "\n")


async def one(cs, model, kind="load"):
    i = counter["i"]
    counter["i"] += 1
    t0 = time.perf_counter()
    row = {"i": i, "model": model, "kind": kind, "t": time.time()}
    try:
        if KIND[model] == "asr":
            fd = aiohttp.FormData()
            fd.add_field("model", model)
            fd.add_field("file", ASR_WAVS[i % len(ASR_WAVS)], filename="a.wav", content_type="audio/wav")
            async with cs.post(URL + "/v1/audio/transcriptions", data=fd) as resp:
                body = await resp.read()
                row.update(status=resp.status, bytes=len(body))
        else:
            async with cs.post(URL + "/v1/audio/speech", json=tts_body(model, i)) as resp:
                th = time.perf_counter()
                n = 0
                async for ch in resp.content.iter_chunked(65536):
                    n += len(ch)
                row.update(status=resp.status, bytes=n, first_ms=(th - t0) * 1e3)
    except Exception as e:
        row["status"] = type(e).__name__
    row["ms"] = (time.perf_counter() - t0) * 1e3
    write(row)


async def vanish(model):
    """A client that sends a request and disappears (RST) once the response starts (or after 0.3 s for ASR)."""
    i = counter["i"]
    counter["i"] += 1
    row = {"i": i, "model": model, "kind": "inject_vanish", "t": time.time()}
    try:
        r, w = await asyncio.open_connection("127.0.0.1", a.port)
        if KIND[model] == "asr":
            wavb = ASR_WAVS[i % len(ASR_WAVS)]
            bnd = "vcsoakboundary"
            body = (f"--{bnd}\r\nContent-Disposition: form-data; name=\"model\"\r\n\r\n{model}\r\n"
                    f"--{bnd}\r\nContent-Disposition: form-data; name=\"file\"; filename=\"a.wav\"\r\n"
                    f"Content-Type: audio/wav\r\n\r\n").encode() + wavb + f"\r\n--{bnd}--\r\n".encode()
            head = (f"POST /v1/audio/transcriptions HTTP/1.1\r\nHost: x\r\nContent-Type: multipart/form-data; "
                    f"boundary={bnd}\r\nContent-Length: {len(body)}\r\n\r\n").encode()
            w.write(head + body)
            await w.drain()
            await asyncio.sleep(0.3)
        else:
            p = json.dumps(tts_body(model, i, " ".join(FIX[i % 500:i % 500 + 4]))).encode()
            w.write(b"POST /v1/audio/speech HTTP/1.1\r\nHost: x\r\nContent-Type: application/json\r\nContent-Length: %d\r\n\r\n"
                    % len(p) + p)
            await w.drain()
            await asyncio.wait_for(r.read(4096), 30)
        sock = w.get_extra_info("socket")
        if sock is not None:
            sock.setsockopt(__import__("socket").SOL_SOCKET, __import__("socket").SO_LINGER, struct.pack("ii", 1, 0))
        w.transport.abort()
        row["status"] = "aborted"
    except Exception as e:
        row["status"] = type(e).__name__
    write(row)


async def malformed(cs, k):
    tts = [m for m in LOAD if KIND[m] == "tts"] or list(LOAD)
    model = tts[k % len(tts)]
    cases = [
        ("bad_json", dict(data=b"{not json", headers={"Content-Type": "application/json"})),
        ("unknown_voice", dict(json={"model": model, "input": "hi", "voice": "no-such-voice-xyz"})),
        ("oversized", dict(json={"model": model, "input": "a" * 50_000})),
        ("unknown_model", dict(json={"model": "no-such-model", "input": "hi"})),
        ("blank", dict(json={"model": model, "input": "   "})),
    ]
    name, kw = cases[k % len(cases)]
    row = {"i": counter["i"], "model": model, "kind": "inject_malformed", "case": name, "t": time.time()}
    counter["i"] += 1
    try:
        async with cs.post(URL + "/v1/audio/speech", **kw) as resp:
            await resp.read()
            row["status"] = resp.status
    except Exception as e:
        row["status"] = type(e).__name__
    write(row)


async def slow_reader(model):
    row = {"i": counter["i"], "model": model, "kind": "inject_slow_reader", "t": time.time()}
    counter["i"] += 1
    t0 = time.perf_counter()
    try:
        r, w = await asyncio.open_connection("127.0.0.1", a.port, limit=1024)
        sock = w.get_extra_info("socket")
        sock.setsockopt(__import__("socket").SOL_SOCKET, __import__("socket").SO_RCVBUF, 4096)
        long_text = " ".join(FIX[:60])
        p = json.dumps(tts_body(model, row["i"], long_text[:30000])).encode()
        w.write(b"POST /v1/audio/speech HTTP/1.1\r\nHost: x\r\nContent-Type: application/json\r\nContent-Length: %d\r\n\r\n"
                % len(p) + p)
        await w.drain()
        got = 0
        while time.perf_counter() - t0 < 90:
            b = await asyncio.wait_for(r.read(1), 35)
            if not b:
                break
            got += 1
            await asyncio.sleep(1.0)
        row.update(status="closed_by_server" if time.perf_counter() - t0 < 90 else "still_open", read_bytes=got)
        w.transport.abort()
    except Exception as e:
        row["status"] = type(e).__name__
    row["ms"] = (time.perf_counter() - t0) * 1e3
    write(row)


def metrics():
    out = {}
    for line in urllib.request.urlopen(URL + "/metrics", timeout=5).read().decode().splitlines():
        if line and not line.startswith("#"):
            k, _, v = line.rpartition(" ")
            try:
                out[k] = float(v)
            except ValueError:
                pass
    return out


def gpu_mib():
    try:
        return int(subprocess.check_output(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                                           timeout=10).split()[0])
    except Exception:
        return None


async def sampler(t0):
    while time.time() - t0 < a.duration + 5:
        if srv.poll() is not None:
            samples.write(json.dumps({"t": time.time() - t0, "server_exit_code": srv.returncode}) + "\n")
            samples.flush()
            return
        try:
            rss = int([l for l in open(f"/proc/{srv.pid}/status") if l.startswith("VmRSS")][0].split()[1])
            m = metrics()
            s = {"t": time.time() - t0, "rss_kib": rss, "gpu_mib": gpu_mib(), "conns": m.get("mm_http_connections")}
            for model in LOAD:
                s[model] = {k: m.get(f'{f}{{model="{model}"}}') for k, f in
                            (("inflight", "mm_requests_inflight"), ("queue", "mm_queue_depth"),
                             ("completed", "mm_completed_total"), ("rejected", "mm_rejected_busy_total"),
                             ("failed", "mm_failed_total"))}
            samples.write(json.dumps(s) + "\n")
            samples.flush()
        except Exception as e:
            samples.write(json.dumps({"t": time.time() - t0, "sample_error": repr(e)}) + "\n")
        await asyncio.sleep(10)


async def poisson(cs, model, rate, t0, tasks):
    while True:
        await asyncio.sleep(random.expovariate(rate))
        el = time.time() - t0
        if el >= a.duration:
            return
        tasks.add(asyncio.create_task(one(cs, model)))
        if el % 300 < 15 and int(el // 300) % len(LOAD) == list(LOAD).index(model) and el > 15:
            tasks.add(asyncio.create_task(one(cs, model, "burst")))  # doubles the rate inside the burst window


async def faults(cs, t0, tasks):
    k = 0
    names = list(LOAD)
    while time.time() - t0 < a.duration - 30:
        await asyncio.sleep(60)
        k += 1
        tasks.add(asyncio.create_task(vanish(names[k % len(names)])))
        if k % 2 == 0:
            tasks.add(asyncio.create_task(malformed(cs, k // 2)))
        if k % 10 == 5:
            tts = [m for m in names if KIND[m] == "tts"]
            if tts:
                tasks.add(asyncio.create_task(slow_reader(tts[(k // 10) % len(tts)])))


async def main():
    random.seed(7)
    t0 = time.time()
    tasks = set()
    conn = aiohttp.TCPConnector(limit=0)
    async with aiohttp.ClientSession(connector=conn, timeout=aiohttp.ClientTimeout(total=900)) as cs:
        samp = asyncio.create_task(sampler(t0))
        gens = [asyncio.create_task(poisson(cs, m, r, t0, tasks)) for m, r in LOAD.items()]
        fl = asyncio.create_task(faults(cs, t0, tasks))
        load = asyncio.gather(*gens)
        await asyncio.wait((load, samp), return_when=asyncio.FIRST_COMPLETED)
        if srv.poll() is not None:
            load.cancel()
        try:
            await load
        except asyncio.CancelledError:
            if srv.poll() is None:
                raise
        elapsed = min(a.duration, time.time() - t0)
        fl.cancel()
        await asyncio.gather(*list(tasks), return_exceptions=True)
        await samp
    rows.flush()
    rc = srv.poll()
    server_exited_early = rc is not None
    final = {}
    drain_s = None
    if not server_exited_early:
        final = metrics()
        srv.send_signal(signal.SIGTERM)
        td = time.time()
        rc = srv.wait(timeout=120)
        drain_s = time.time() - td
    # summary
    rs = [json.loads(l) for l in open(OUT / "requests.jsonl")]
    ss = [json.loads(l) for l in open(OUT / "samples.jsonl") if "rss_kib" in l]
    per = {}
    for m in LOAD:
        mine = [r for r in rs if r["model"] == m and not r["kind"].startswith("inject")]
        ok = [r for r in mine if r.get("status") == 200]
        lat = sorted(r["ms"] for r in ok)
        pct = lambda p: lat[min(len(lat) - 1, int(p * (len(lat) - 1) + 0.5))] if lat else None
        errs = [r for r in mine if r.get("status") not in (200, 429)]
        per[m] = {"kind": KIND[m], "rate_rps": LOAD[m], "requests": len(mine), "ok": len(ok),
                  "rejected_429": sum(r.get("status") == 429 for r in mine), "errors": len(errs),
                  "error_rate": len(errs) / max(1, len(mine)), "error_kinds": sorted({str(r.get("status")) for r in errs}),
                  "ms_p50": pct(.5), "ms_p95": pct(.95), "ms_p99": pct(.99)}
    inj = {}
    for r in rs:
        if r["kind"].startswith("inject"):
            key = r["kind"] + (":" + r["case"] if "case" in r else "")
            inj.setdefault(key, {}).setdefault(str(r.get("status")), 0)
            inj[key][str(r.get("status"))] += 1
    late = [s for s in ss if s["t"] >= 900]
    slope = None
    if len(late) > 10:
        n = len(late)
        mx = sum(s["t"] for s in late) / n
        my = sum(s["rss_kib"] for s in late) / n
        slope = sum((s["t"] - mx) * (s["rss_kib"] - my) for s in late) / max(1e-9, sum((s["t"] - mx) ** 2 for s in late))
        slope = slope * 3600 / 1024  # MiB/h
    gpus = [s["gpu_mib"] for s in ss if s.get("gpu_mib") is not None]
    summary = {"duration_s": elapsed, "requested_duration_s": a.duration, "load_s": load_s,
               "models": per, "injected": inj, "server_exited_early": server_exited_early,
               "rss_mib_start": ss[0]["rss_kib"] / 1024 if ss else None,
               "rss_mib_end": ss[-1]["rss_kib"] / 1024 if ss else None, "rss_slope_mib_per_h_after_15min": slope,
               "gpu_mib_min": min(gpus) if gpus else None, "gpu_mib_max": max(gpus) if gpus else None,
               "final_inflight": {m: final.get(f'mm_requests_inflight{{model="{m}"}}') for m in LOAD},
               "final_queue": {m: final.get(f'mm_queue_depth{{model="{m}"}}') for m in LOAD},
               "server_exit_code": rc, "sigterm_exit_code": None if server_exited_early else rc, "drain_s": drain_s,
               "total_errors": sum(p["errors"] for p in per.values()),
               "total_requests": sum(p["requests"] for p in per.values())}
    summary["error_rate_all"] = summary["total_errors"] / max(1, summary["total_requests"])
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary))
    return 1 if server_exited_early or rc != 0 else 0


raise SystemExit(asyncio.run(main()))
