#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Production checks for the cuda-sano backend through multimodal-server:
validation (4xx, fails closed), overload (429 latency at ~4x capacity, admitted requests complete), cancellation
(client disconnect -> in-flight gauge back to 0), stream == complete bytes, production text mode on a long text,
SIGTERM drain. Each test starts a fresh server.

usage: prod_check.py --server BIN --config-template CFG.json --fixtures open-en.jsonl --out DIR
CFG.json: a multimodal-server config with one model named "sano" (engine + pack + options); max_inflight/max_queue are
overridden per test. Prints one JSON line per test and writes DIR/results.json. Needs aiohttp."""
import argparse, asyncio, json, os, signal, subprocess, time, urllib.request
from pathlib import Path

import aiohttp


def metrics(port):
    out = {}
    for line in urllib.request.urlopen(f"http://127.0.0.1:{port}/metrics", timeout=5).read().decode().splitlines():
        if line and not line.startswith("#"):
            k, _, v = line.rpartition(" ")
            try:
                out[k] = float(v)
            except ValueError:
                pass
    return out


class Server:
    def __init__(self, a, name, inflight=256, queue=1024, port=8240):
        self.port = port
        cfg = json.loads(Path(a.config_template).read_text())
        cfg["models"][0].update(max_inflight=inflight, max_queue=queue, queue_timeout_ms=600000)
        p = Path(a.out) / f"{name}.json"
        p.write_text(json.dumps(cfg))
        self.log = open(Path(a.out) / f"{name}.log", "w")
        self.p = subprocess.Popen([a.server, "--config", str(p), "--host", "127.0.0.1", "--port", str(port),
                                   "--allow-no-auth"], stdout=self.log, stderr=subprocess.STDOUT)
        for _ in range(600):
            try:
                urllib.request.urlopen(f"http://127.0.0.1:{port}/ready", timeout=1)
                return
            except Exception:
                time.sleep(0.1)
        raise RuntimeError(f"{name}: server not ready")

    def stop(self, sig=signal.SIGTERM, timeout=60):
        self.p.send_signal(sig)
        try:
            return self.p.wait(timeout)
        finally:
            self.log.close()


def body(text, **kw):
    return {"model": "sano", "input": text, "voice": "amy", "response_format": "pcm", "stream": False, **kw}


async def post(sess, port, b, read=True):
    t0 = time.perf_counter()
    async with sess.post(f"http://127.0.0.1:{port}/v1/audio/speech", json=b) as r:
        data = await r.read() if read else b""
        return r.status, (time.perf_counter() - t0) * 1e3, data, dict(r.headers)


async def t_validation(a, fx):
    s = Server(a, "validation")
    cases = [("empty", body(""), 400), ("bad_voice", body("Hi.", voice="NoSuchVoice"), 400),
             ("speed", body("Hi.", speed=1.5), 400), ("bad_control", body("Hi.", control={"x": 1}), 400),
             ("bad_text_mode", body("Hi.", control={"text_mode": "fast"}), 400)]
    got = {}
    async with aiohttp.ClientSession() as sess:
        for name, b, want in cases:
            st, _, data, _ = await post(sess, s.port, b)
            got[name] = {"status": st, "want_class": want, "body": data[:160].decode(errors="replace")}
    s.stop()
    ok = all(400 <= v["status"] < 500 for v in got.values())
    return {"test": "validation", "pass": ok, "cases": got}


async def t_overload(a, fx):
    s = Server(a, "overload", inflight=64, queue=64)
    async with aiohttp.ClientSession(connector=aiohttp.TCPConnector(limit=0)) as sess:
        res = await asyncio.gather(*[post(sess, s.port, body(fx[i % len(fx)])) for i in range(640)])
        m = metrics(s.port)
    s.stop()
    rej = sorted(ms for st, ms, _, _ in res if st == 429)
    ok200 = [r for r in res if r[0] == 200]
    p99 = rej[int(0.99 * (len(rej) - 1))] if rej else None
    other = sorted({st for st, *_ in res} - {200, 429})
    # Server-side latency (arrival -> 429 written), from the server's own histogram: the client-side numbers above
    # include 640 simultaneous TCP connects and are descriptive only.
    bk = sorted(((float(k.split('le="')[1].split('"')[0]) if 'le="+Inf"' not in k else float("inf")), v)
                for k, v in m.items() if k.startswith("mm_reject_latency_seconds_bucket") and 'route="speech"' in k)
    total = bk[-1][1] if bk else 0
    srv_p99 = next((le for le, c in bk if total and c >= 0.99 * total), None)
    return {"test": "overload", "pass": bool(rej) and srv_p99 is not None and srv_p99 <= 0.010 and not other and
            all(len(d) > 0 for _, _, d, _ in ok200),
            "requests": len(res), "ok": len(ok200), "rejected_429": len(rej),
            "server_reject_s_p99_bucket": srv_p99, "server_reject_buckets": bk,
            "client_reject_ms_p50": rej[len(rej) // 2] if rej else None, "client_reject_ms_p99": p99,
            "retry_after": next((h.get("Retry-After") for st, _, _, h in res if st == 429), None),
            "other_statuses": other, "metrics_rejected": m.get('mm_rejected_busy_total{model="sano"}')}


async def t_cancel(a, fx):
    s = Server(a, "cancel")
    long_text = " ".join(fx[100:104])  # ~30 s of speech, one reference-mode pass
    async with aiohttp.ClientSession(connector=aiohttp.TCPConnector(limit=0)) as sess:
        tasks = [asyncio.create_task(post(sess, s.port, body(long_text))) for _ in range(48)]
        await asyncio.sleep(0.05)
        for t in tasks:
            t.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
    t_close = time.perf_counter()
    back = None
    for _ in range(200):
        m = metrics(s.port)
        if m.get('mm_requests_inflight{model="sano"}', 1) == 0 and m.get('mm_engine_active_requests{model="sano"}', 1) == 0:
            back = (time.perf_counter() - t_close) * 1e3
            break
        await asyncio.sleep(0.01)
    m = metrics(s.port)
    async with aiohttp.ClientSession() as sess:  # the server still serves after the cancels
        st, _, data, _ = await post(sess, s.port, body(fx[0]))
    s.stop()
    return {"test": "cancel", "pass": back is not None and back <= 100.0 and st == 200 and len(data) > 0,
            "inflight_zero_after_ms": back, "cancelled_total": {k: v for k, v in m.items() if "cancel" in k},
            "after_cancel_status": st}


async def t_stream_bytes(a, fx):
    s = Server(a, "stream")
    out = []
    async with aiohttp.ClientSession() as sess:
        for t in fx[:8]:
            _, _, full, _ = await post(sess, s.port, body(t))
            async with sess.post(f"http://127.0.0.1:{s.port}/v1/audio/speech", json=body(t, stream=True)) as r:
                chunks = [c async for c in r.content.iter_any()]
            out.append(b"".join(chunks) == full)
        _, _, wav, h = await post(sess, s.port, body(fx[0], response_format="wav"))
    s.stop()
    return {"test": "stream_bytes", "pass": all(out) and wav[:4] == b"RIFF", "identical": sum(out), "of": len(out),
            "wav_content_type": h.get("Content-Type")}


async def t_production_long(a, fx):
    s = Server(a, "production")
    long_text = " ".join(fx[200:240])  # ~5 min of speech: over max_frames as one pass, fine in production mode
    async with aiohttp.ClientSession() as sess:
        st_p, ms_p, d_p, _ = await post(sess, s.port, body(long_text, control={"text_mode": "production"}))
        st_r, _, d_r, _ = await post(sess, s.port, body(long_text))
    s.stop()
    return {"test": "production_long", "pass": st_p == 200 and len(d_p) > 0 and 400 <= st_r < 500,
            "production_status": st_p, "production_audio_s": len(d_p) / 2 / 22050, "production_ms": ms_p,
            "reference_mode_status": st_r, "reference_mode_note": "one pass over max_frames fails closed (413/4xx)"}


async def t_drain(a, fx):
    s = Server(a, "drain")
    async with aiohttp.ClientSession(connector=aiohttp.TCPConnector(limit=0)) as sess:
        tasks = [asyncio.create_task(post(sess, s.port, body(fx[i]))) for i in range(32)]
        await asyncio.sleep(0.05)
        s.p.send_signal(signal.SIGTERM)
        res = await asyncio.gather(*tasks, return_exceptions=True)
    rc = s.p.wait(60)
    s.log.close()
    ok = [r for r in res if not isinstance(r, Exception) and r[0] == 200]
    return {"test": "drain", "pass": rc == 0 and len(ok) == len(res), "exit_code": rc, "completed": len(ok),
            "of": len(res)}


async def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--server", required=True)
    ap.add_argument("--config-template", required=True)
    ap.add_argument("--fixtures", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("tests", nargs="*")
    a = ap.parse_args()
    Path(a.out).mkdir(parents=True, exist_ok=True)
    fx = [json.loads(l)["text"] for l in Path(a.fixtures).read_text().splitlines() if l.strip()]
    tests = {"validation": t_validation, "overload": t_overload, "cancel": t_cancel, "stream_bytes": t_stream_bytes,
             "production_long": t_production_long, "drain": t_drain}
    results = []
    for name in (a.tests or list(tests)):
        try:
            r = await tests[name](a, fx)
        except Exception as e:  # a crashed test is a failed test
            r = {"test": name, "pass": False, "error": repr(e)}
        print(json.dumps(r), flush=True)
        results.append(r)
    Path(a.out, "results.json").write_text(json.dumps(results, indent=1))
    return 0 if all(r["pass"] for r in results) else 1


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
