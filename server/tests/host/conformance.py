#!/usr/bin/env python3
"""Audio or transcription conformance for one plugin behind multimodal-server.

    python3 conformance.py --server build/<preset>/bin/multimodal-server --config my.json --model <name> \
        [--voice V] [--text-file fixtures.jsonl] [--asr-wav clip.wav] [--out DIR] [--taskset 0-11]

The config must list the model (any engine); the script starts and stops the server itself (fresh process per test
group). TTS checks: models, formats (6 + magic bytes), OpenAI SDK (if `openai` is importable), SSE (== chunked
PCM when seeded), repeat determinism, c1 vs c16 bytes, cancel-on-disconnect (in-flight back to 0, ms), overload
burst (429 + Retry-After, reject p99 ms, no 5xx), validation (400/404/413), SIGTERM drain (in-flight finish 200,
exit 0). ASR checks: models, 5 response formats, SSE, repeat + c1 vs c16 text identity, cancel, overload, validation,
drain. Output: <out>/conformance.json, one JSON line per check on stdout, final {"summary": ...}.
Needs: aiohttp (and optionally openai). Exit 0 = every check PASS (INFO rows never fail).
"""
import argparse
import asyncio
import hashlib
import json
import os
import signal
import socket
import struct
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

import aiohttp

ap = argparse.ArgumentParser()
ap.add_argument("--server", required=True)
ap.add_argument("--config", required=True)
ap.add_argument("--model", required=True)
ap.add_argument("--voice", default="")
ap.add_argument("--text-file", default="")
ap.add_argument("--asr-wav", default="")
ap.add_argument("--out", default="conformance-out")
ap.add_argument("--port", type=int, default=8700)
ap.add_argument("--taskset", default="")
ap.add_argument("--long-text-repeat", type=int, default=12)
a = ap.parse_args()
OUT = Path(a.out)
OUT.mkdir(parents=True, exist_ok=True)
URL = f"http://127.0.0.1:{a.port}"
R = {}
TEXTS = ([json.loads(l)["text"] for l in open(a.text_file) if l.strip()] if a.text_file else [
    "The quick brown fox jumps over the lazy dog.", "Voice dot cpp serves every model through one C interface.",
    "Please call me back after three o'clock tomorrow.", "It was a bright cold day in April.",
    "Production readiness is a list of tests that pass or fail.", "How much wood would a woodchuck chuck?",
    "The meeting moved to the second floor.", "Numbers like 42 and 3.5 should be read out loud."] * 4)


def rec(name, verdict, **kw):
    R[name] = {"check": name, "verdict": verdict, **kw}
    print(json.dumps(R[name]), flush=True)
    (OUT / "conformance.json").write_text(json.dumps(R, indent=1))


class Server:
    def __init__(self, tag):
        cmd = (["taskset", "-c", a.taskset] if a.taskset else []) + [a.server, "--config", a.config, "--port",
                                                                     str(a.port), "--drain-timeout-s", "60"]
        self.log = OUT / f"server-{tag}.log"
        self.p = subprocess.Popen(cmd, stdout=open(self.log, "w"), stderr=subprocess.STDOUT)
        t = time.time()
        while True:
            try:
                urllib.request.urlopen(URL + "/ready", timeout=1)
                break
            except Exception:
                if self.p.poll() is not None or time.time() - t > 600:
                    raise RuntimeError("server did not become ready: " + self.log.read_text()[-600:])
                time.sleep(0.25)
        self.ready_s = time.time() - t
        self.models = {m["id"]: m for m in json.loads(urllib.request.urlopen(URL + "/v1/models").read())["data"]}

    def gauge(self, name):
        txt = urllib.request.urlopen(URL + "/metrics", timeout=5).read().decode()
        for line in txt.splitlines():
            if line.startswith(f'{name}{{model="{a.model}"}}'):
                return float(line.rsplit(" ", 1)[1])
        return None

    def stop(self, sig=signal.SIGTERM, timeout=120):
        if self.p.poll() is None:
            self.p.send_signal(sig)
            try:
                self.p.wait(timeout=timeout)
            except subprocess.TimeoutExpired:
                self.p.kill()
                self.p.wait()
        return self.p.returncode


def sha(b):
    return hashlib.sha256(b).hexdigest()[:16]


def wav_of(pcm16, rate):
    return (b"RIFF" + struct.pack("<I", 36 + len(pcm16)) + b"WAVEfmt " + struct.pack("<IHHIIHH", 16, 1, 1, rate,
            rate * 2, 2, 16) + b"data" + struct.pack("<I", len(pcm16)) + pcm16)


MAGIC = {"wav": [b"RIFF"], "mp3": [b"ID3", b"\xff\xfb", b"\xff\xf3", b"\xff\xf2"], "opus": [b"OggS"],
         "flac": [b"fLaC"], "aac": [b"\xff\xf1", b"\xff\xf9", b"ADIF"]}


# ------------------------------------------------------------------------------------------------- TTS
def tts_body(text, **kw):
    b = {"model": a.model, "input": text, "response_format": "pcm", "seed": 7}
    if a.voice:
        b["voice"] = a.voice
    b.update(kw)
    return b


async def post_tts(cs, body):
    async with cs.post(URL + "/v1/audio/speech", json=body) as r:
        return r.status, await r.read(), dict(r.headers)


async def tts_checks(s):
    info = s.models[a.model]
    rate = info.get("sample_rate", 24000)
    seeded, binv = info.get("seeded_determinism", False), info.get("batch_invariant", False)
    rec("models", "PASS" if info.get("kind") == "tts" else "FAIL", ready_s=round(s.ready_s, 2),
        **{k: info.get(k) for k in ("plugin", "engine", "kind", "precision_tier", "sample_rate", "lane",
                                    "seeded_determinism", "batch_invariant", "streaming_audio", "sessions")})
    timeout = aiohttp.ClientTimeout(total=900)
    async with aiohttp.ClientSession(timeout=timeout) as cs:
        # formats
        res = {}
        for f in ["pcm", "wav", "mp3", "opus", "aac", "flac"]:
            st, b, h = await post_tts(cs, tts_body(TEXTS[0], response_format=f, stream=False))
            ok = st == 200 and len(b) > 0 and (f == "pcm" or any(b.startswith(m) for m in MAGIC[f]))
            res[f] = {"status": st, "bytes": len(b), "ok": ok, "content_type": h.get("Content-Type")}
        rec("formats", "PASS" if all(v["ok"] for v in res.values()) else "FAIL", formats=res)
        # repeat determinism (c1, same seed)
        st1, p1, _ = await post_tts(cs, tts_body(TEXTS[1], stream=True))
        st2, p2, _ = await post_tts(cs, tts_body(TEXTS[1], stream=True))
        same = st1 == st2 == 200 and p1 == p2
        rec("repeat_determinism", "PASS" if same or not seeded else "FAIL", identical=same, seeded_cap=seeded,
            hashes=[sha(p1), sha(p2)])
        # SSE == chunked
        async with cs.post(URL + "/v1/audio/speech", json=tts_body(TEXTS[1], stream=True, stream_format="sse")) as r:
            raw = await r.read()
            sst = r.status
        audio, types = b"", []
        import base64
        for line in raw.decode(errors="replace").splitlines():
            if line.startswith("data: "):
                try:
                    ev = json.loads(line[6:])
                except ValueError:
                    continue
                types.append(ev.get("type"))
                if ev.get("type") == "speech.audio.delta":
                    audio += base64.b64decode(ev.get("audio", ""))
        ok = sst == 200 and "speech.audio.done" in types and (audio == p1 if seeded else len(audio) > 0)
        rec("sse", "PASS" if ok else "FAIL", status=sst, events=len(types), equal_to_chunked=audio == p1)
        # c1 vs c16 bytes
        n = 16
        c1 = []
        for i in range(n):
            st, b, _ = await post_tts(cs, tts_body(TEXTS[i % len(TEXTS)], seed=100 + i, stream=True))
            c1.append(b if st == 200 else None)
        async def post_retry(body):  # a small max_queue (set for the overload row) may 429 part of the burst
            t_end = time.time() + 900
            while True:
                r = await post_tts(cs, body)
                if r[0] != 429 or time.time() > t_end:
                    return r
                await asyncio.sleep(0.25)
        c16 = await asyncio.gather(*[post_retry(tts_body(TEXTS[i % len(TEXTS)], seed=100 + i, stream=True))
                                     for i in range(n)])
        eq = sum(1 for i in range(n) if c1[i] is not None and c16[i][0] == 200 and c16[i][1] == c1[i])
        ok16 = all(x[0] == 200 for x in c16)
        verdict = ("PASS" if eq == n else ("FAIL" if binv else "INFO")) if ok16 else "FAIL"
        rec("c1_vs_c16_bytes", verdict, identical=eq, of=n, batch_invariant_cap=binv,
            note="INFO = the plugin does not claim batch invariance (plan 2.4 row stays open)")
        # validation
        cases = [("empty_input", tts_body("   "), (400,)), ("unknown_model", dict(tts_body("Hi"), model="no-such-model"), (404,)),
                 ("too_long", tts_body("a" * 40001), (413,)), ("bad_format", tts_body("Hi", response_format="ogg"), (400,)),
                 ("bad_voice", tts_body("Hi", voice="NoSuchVoice-xyz"), (400, 404))]
        got = []
        for name, body, want in cases:
            st, b, _ = await post_tts(cs, body)
            got.append({"case": name, "status": st, "pass": st in want})
        rec("validation", "PASS" if all(g["pass"] for g in got) else "FAIL", cases=got)
    await cancel_check(s, lambda: tts_body(" ".join(TEXTS[:a.long_text_repeat]), stream=True), tts=True)
    long_text = " ".join(TEXTS[:max(2, a.long_text_repeat // 3)])  # seats stay busy while the probes run
    await overload_check(s, lambda i: tts_body(long_text, seed=i, stream=True), tts=True)


# ------------------------------------------------------------------------------------------------- ASR
def asr_form(wavb, **kw):
    fd = aiohttp.FormData()
    fd.add_field("model", a.model)
    for k, v in kw.items():
        fd.add_field(k, str(v))
    fd.add_field("file", wavb, filename="clip.wav", content_type="audio/wav")
    return fd


async def post_asr(cs, wavb, **kw):
    async with cs.post(URL + "/v1/audio/transcriptions", data=asr_form(wavb, **kw)) as r:
        return r.status, await r.read()


async def asr_checks(s):
    info = s.models[a.model]
    rec("models", "PASS" if info.get("kind") == "asr" else "FAIL", ready_s=round(s.ready_s, 2),
        **{k: info.get(k) for k in ("plugin", "engine", "kind", "precision_tier", "sample_rate", "lane",
                                    "batch_invariant", "word_timestamps")})
    wavb = open(a.asr_wav, "rb").read()
    async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=900)) as cs:
        res = {}
        for f in ["json", "text", "verbose_json", "srt", "vtt"]:
            st, b = await post_asr(cs, wavb, response_format=f)
            t = b.decode(errors="replace")
            ok = st == 200 and (f not in ("json", "verbose_json") or "text" in json.loads(t)) and \
                (f != "vtt" or t.startswith("WEBVTT")) and (f != "srt" or "-->" in t)
            res[f] = {"status": st, "ok": ok, "head": t[:80]}
        rec("formats", "PASS" if all(v["ok"] for v in res.values()) else "FAIL", formats=res)
        async with cs.post(URL + "/v1/audio/transcriptions", data=asr_form(wavb, stream="true")) as r:
            raw = (await r.read()).decode(errors="replace")
            ok = r.status == 200 and "transcript.text.done" in raw
        rec("sse", "PASS" if ok else "FAIL", status=r.status)
        texts = [json.loads((await post_asr(cs, wavb))[1])["text"] for _ in range(2)]
        rec("repeat_determinism", "PASS" if texts[0] == texts[1] else "FAIL", text=texts[0][:120])
        async def asr_retry():  # retried 429s have no fairness: allow a slow CPU model 15 min to serve all 16
            t_end = time.time() + 900
            while True:
                r = await post_asr(cs, wavb)
                if r[0] != 429 or time.time() > t_end:
                    return r
                await asyncio.sleep(0.25)
        c16 = await asyncio.gather(*[asr_retry() for _ in range(16)])
        eq = sum(1 for st, b in c16 if st == 200 and json.loads(b)["text"] == texts[0])
        rec("c1_vs_c16_text", "PASS" if eq == 16 else "FAIL", identical=eq, of=16)
        fd = aiohttp.FormData()
        fd.add_field("model", a.model)
        for i in range(3):
            fd.add_field("file", wavb, filename=f"clip{i}.wav", content_type="audio/wav")
        async with cs.post(URL + "/v1/audio/transcriptions", data=fd) as r:
            st, b = r.status, await r.read()
        listed = json.loads(b).get("transcripts", []) if st == 200 else []
        ok = [t.get("file") for t in listed] == ["clip0.wav", "clip1.wav", "clip2.wav"] and \
            all(t.get("text") == texts[0] for t in listed)
        rec("several_files", "PASS" if ok else "FAIL", status=st, files=len(listed))
        got = []
        for name, kw, want in [("bad_format", {"response_format": "xml"}, 400)]:
            st, _ = await post_asr(cs, wavb, **kw)
            got.append({"case": name, "status": st, "pass": st == want})
        st, _ = await post_asr(cs, b"RIFFgarbage" * 10)
        got.append({"case": "garbage_audio", "status": st, "pass": 400 <= st < 500})
        fd = aiohttp.FormData()
        fd.add_field("model", a.model)
        async with cs.post(URL + "/v1/audio/transcriptions", data=fd) as r:
            got.append({"case": "no_file", "status": r.status, "pass": r.status == 400})
        rec("validation", "PASS" if all(g["pass"] for g in got) else "FAIL", cases=got)
    long_wav = wav_long(wavb)
    await cancel_check(s, lambda: long_wav, tts=False)
    # burst: long clips keep the seats busy; probes (i >= 10,000): the short clip, so the probe measures admission,
    # not the upload of a 2 MB body (the model name is inside the multipart body: a 429 needs the whole body read)
    await overload_check(s, lambda i: wavb if i >= 10_000 else long_wav, tts=False)


def wav_long(wavb):
    # concatenate the clip's PCM (16-bit WAV assumed) to ~60 s so a cancel lands mid-request
    i = wavb.find(b"data")
    rate = struct.unpack("<I", wavb[24:28])[0]
    pcm = wavb[i + 8:]
    reps = max(1, int(60 * rate * 2 / max(1, len(pcm))))
    return wav_of(pcm * reps, rate)


# ------------------------------------------------------------------------------------------------- shared
async def cancel_check(s, body_fn, tts):
    """Send a long request, then reset the TCP connection; in-flight must reach 0 within 100 ms (plan 2.4)."""
    base = s.gauge("mm_requests_inflight") or 0
    sock = socket.create_connection(("127.0.0.1", a.port))
    if tts:
        payload = json.dumps(body_fn()).encode()
        req = (f"POST /v1/audio/speech HTTP/1.1\r\nHost: x\r\nContent-Type: application/json\r\n"
               f"Content-Length: {len(payload)}\r\n\r\n").encode() + payload
    else:
        wavb = body_fn()
        bnd = "vcconfboundary"
        payload = (f"--{bnd}\r\nContent-Disposition: form-data; name=\"model\"\r\n\r\n{a.model}\r\n--{bnd}\r\n"
                   f"Content-Disposition: form-data; name=\"file\"; filename=\"a.wav\"\r\nContent-Type: audio/wav\r\n\r\n"
                   ).encode() + wavb + f"\r\n--{bnd}--\r\n".encode()
        req = (f"POST /v1/audio/transcriptions HTTP/1.1\r\nHost: x\r\nContent-Type: multipart/form-data; boundary={bnd}"
               f"\r\nContent-Length: {len(payload)}\r\n\r\n").encode() + payload
    sock.sendall(req)
    t = time.time()
    if tts:
        sock.recv(4096)  # first bytes of the response: the request is running
    else:
        while (s.gauge("mm_requests_inflight") or 0) <= base and time.time() - t < 30:
            time.sleep(0.005)
    sock.setsockopt(socket.SOL_SOCKET, socket.SO_LINGER, struct.pack("ii", 1, 0))
    t0 = time.perf_counter()
    sock.close()  # RST
    gone = None
    while time.perf_counter() - t0 < 5:
        if (s.gauge("mm_requests_inflight") or 0) <= base:
            gone = (time.perf_counter() - t0) * 1000
            break
        time.sleep(0.002)
    rec("cancel_on_disconnect", "PASS" if gone is not None and gone <= 100 else "FAIL",
        inflight_zero_after_ms=None if gone is None else round(gone, 1), target_ms=100)


def reject_hist():
    """Server-side mm_reject_latency_seconds buckets (arrival -> 429 written), summed over routes: {le: count}."""
    txt = urllib.request.urlopen(URL + "/metrics", timeout=5).read().decode()
    out = {}
    for line in txt.splitlines():
        if line.startswith("mm_reject_latency_seconds_bucket{"):
            le = line.split('le="', 1)[1].split('"', 1)[0]
            out[le] = out.get(le, 0) + float(line.rsplit(" ", 1)[1])
    return out


def hist_p99_le(before, after):
    keys = sorted((k for k in after if k != "+Inf"), key=float) + ["+Inf"]
    d = {k: after.get(k, 0) - before.get(k, 0) for k in keys}
    total = d["+Inf"]
    if total <= 0:
        return None
    for k in keys:
        if d[k] >= 0.99 * total:
            return None if k == "+Inf" else float(k) * 1000
    return None


async def overload_check(s, body_fn, tts):
    info = s.models[a.model]
    h0 = reject_hist()
    # Burst = 2x what the model admits at once; set a small max_queue in the config used here (e.g. 2).
    n = min(200, 2 * (int(info.get("max_inflight", 4)) + int(info.get("max_queue", 0))) + 4)
    lat, sts, ra, codes = [], [], set(), {}

    def note429(r, b, t):
        if r.status != 429:
            return
        try:
            code = json.loads(b)["error"]["code"]
        except Exception:
            code = "?"
        codes[code] = codes.get(code, 0) + 1
        if code == "server_overloaded":  # admission-time reject (queue_timeout 429s waited in the queue by design)
            lat.append((time.perf_counter() - t) * 1000)
            ra.add(r.headers.get("Retry-After"))

    async def one(cs, i):
        t = time.perf_counter()
        if tts:
            async with cs.post(URL + "/v1/audio/speech", json=body_fn(i)) as r:
                b = await r.read()
                note429(r, b, t)
                sts.append(r.status)
        else:
            async with cs.post(URL + "/v1/audio/transcriptions", data=asr_form(body_fn(i))) as r:
                b = await r.read()
                note429(r, b, t)
                sts.append(r.status)
    def probes():
        """Sequential 429 probes on their own connection while the burst holds every seat and queue slot: the
        reject latency without the burst client's own event-loop queueing."""
        import http.client
        out = []
        for i in range(20):
            c = http.client.HTTPConnection("127.0.0.1", a.port, timeout=30)
            if tts:
                body, hdr, path = json.dumps(body_fn(10_000 + i)).encode(), {"Content-Type": "application/json"}, "/v1/audio/speech"
            else:
                wavb = body_fn(10_000 + i)
                bnd = "vcprobe"
                body = (f"--{bnd}\r\nContent-Disposition: form-data; name=\"model\"\r\n\r\n{a.model}\r\n--{bnd}\r\n"
                        f"Content-Disposition: form-data; name=\"file\"; filename=\"a.wav\"\r\nContent-Type: audio/wav\r\n\r\n"
                        ).encode() + wavb + f"\r\n--{bnd}--\r\n".encode()
                hdr, path = {"Content-Type": f"multipart/form-data; boundary={bnd}"}, "/v1/audio/transcriptions"
            t = time.perf_counter()
            c.request("POST", path, body=body, headers=hdr)
            r = c.getresponse()
            st = r.status
            if st == 429:
                r.read()
                out.append((time.perf_counter() - t) * 1000)
            c.close()  # a 200 (seat freed) is dropped unread: the server cancels it
            time.sleep(0.05)
        return out

    async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=900),
                                     connector=aiohttp.TCPConnector(limit=0)) as cs:
        burst = asyncio.gather(*[one(cs, i) for i in range(n)])
        await asyncio.sleep(0.3)
        probe_ms = await asyncio.get_running_loop().run_in_executor(None, probes)
        await burst
    probe_ms.sort()
    probe_p99 = probe_ms[min(len(probe_ms) - 1, int(0.99 * (len(probe_ms) - 1) + 0.5))] if probe_ms else None
    lat.sort()
    p99 = lat[min(len(lat) - 1, int(0.99 * (len(lat) - 1) + 0.5))] if lat else None
    srv_p99 = hist_p99_le(h0, reject_hist())  # upper bucket bound: the server's own arrival -> 429 written time
    bad = [x for x in sts if x not in (200, 429)]
    # Gate (plan 2.4: 429 within 10 ms) on the sequential probes; the burst client's own number also carries its
    # event-loop queueing when it drives 100+ concurrent streams, and the histogram bound is the server's own view.
    ok = not bad and sts.count(429) > 0 and probe_p99 is not None and probe_p99 <= 10 and ra and None not in ra
    rec("overload_burst", "PASS" if ok else ("INFO" if not lat and not bad else "FAIL"), burst=n,
        ok_200=sts.count(200), rejected_429=sts.count(429), codes_429=codes, other=bad[:10], reject_ms_p99_probe=probe_p99, probes_429=len(probe_ms), reject_ms_p99_burst_client=p99,
        reject_ms_p99_server_le=srv_p99,
        retry_after=sorted(x for x in ra if x), note="INFO = the burst never exceeded max_inflight + max_queue")


async def drain_check(tts):
    s = Server("drain")
    # Only requests that hold an engine seat: queued ones may legitimately 429 (queue_timeout) on slow models.
    k = max(1, min(4, int(s.models[a.model].get("max_inflight", 4))))
    async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=900)) as cs:
        if tts:
            tasks = [asyncio.create_task(post_tts(cs, tts_body(TEXTS[i], seed=i, stream=True))) for i in range(k)]
        else:
            wavb = open(a.asr_wav, "rb").read()
            tasks = [asyncio.create_task(post_asr(cs, wavb)) for _ in range(k)]
        await asyncio.sleep(0.3)
        t = time.time()
        s.p.send_signal(signal.SIGTERM)
        res = await asyncio.gather(*tasks, return_exceptions=True)
    rc = s.p.wait(timeout=180)
    sts = [r[0] if isinstance(r, tuple) else repr(r) for r in res]
    rec("sigterm_drain", "PASS" if rc == 0 and all(x == 200 for x in sts) else "FAIL", statuses=sts, exit_code=rc,
        exit_after_s=round(time.time() - t, 2))


def main():
    s = Server("main")
    kind = s.models.get(a.model, {}).get("kind")
    if kind is None:
        rec("models", "FAIL", error=f"{a.model} not in /v1/models: {list(s.models)}")
        s.stop()
        sys.exit(1)
    if kind == "asr" and not a.asr_wav:
        sys.exit("--asr-wav is required for an ASR model")
    try:
        asyncio.run(tts_checks(s) if kind == "tts" else asr_checks(s))
    finally:
        rc = s.stop()
    asyncio.run(drain_check(kind == "tts"))
    summary = {k: v["verdict"] for k, v in R.items()}
    print(json.dumps({"summary": summary, "model": a.model}))
    (OUT / "conformance.json").write_text(json.dumps(R, indent=1))
    sys.exit(0 if all(v in ("PASS", "INFO") for v in summary.values()) else 1)


main()
