#!/usr/bin/env python3
"""Production checks for the kokoro plugin behind multimodal-server, against a running server.

  prod_check.py --url http://127.0.0.1:8300 --model hexgrad/Kokoro-82M --out result.json [--hashes FILE]

1. API: wav (buffered) header + length, pcm stream, speed 0.5 / 2.0, long text (multi-segment), bad voice -> 4xx,
   empty input -> 4xx.
2. Cancellation: 32 concurrent streaming requests, each client disconnects 150 ms after sending; then the
   mm_requests_inflight gauge must reach 0 (time from the last disconnect is reported; plan gate <= 100 ms).
3. Overload: 4x max_inflight+max_queue concurrent requests; 429 count and the slowest 429 latency (gate <= 10 ms).
4. Determinism: PCM SHA-256 of 16 fixed texts (seed 0) written to --hashes (compare two fresh server processes).
"""
import argparse
import asyncio
import hashlib
import json
import struct
import time

import aiohttp

TEXTS = [
    "The quick brown fox jumps over the lazy dog.",
    "She sells sea shells by the sea shore, and the shells she sells are surely seashells.",
    "In nineteen ninety eight, the company moved its headquarters to a small town near the coast.",
    "Please call Stella and ask her to bring these things with her from the store.",
    "A rainbow is a meteorological phenomenon caused by reflection, refraction and dispersion of light.",
    "Turn left at the second traffic light, then continue for about two kilometres.",
    "The museum will be closed on Monday for maintenance, but it reopens on Tuesday morning.",
    "Good morning! How are you doing today? I hope everything is going well.",
    "Scientists have discovered a new species of frog in the rainforests of South America.",
    "The recipe calls for two cups of flour, one cup of sugar, and three large eggs.",
    "He walked slowly along the beach, listening to the waves and the cries of the gulls.",
    "Our flight was delayed by three hours because of a storm over the mountains.",
    "Remember to save your work often, especially when the power supply is unreliable.",
    "The orchestra played a beautiful symphony that moved many people in the audience to tears.",
    "Learning a new language takes patience, practice, and a willingness to make mistakes.",
    "Under the old bridge, a family of ducks swam quietly through the reeds.",
]


async def speech(sess, url, model, text, fmt="pcm", stream=True, speed=1.0, voice="af_heart", seed=0):
    body = {"model": model, "input": text, "voice": voice, "response_format": fmt, "stream": stream, "speed": speed,
            "seed": seed}
    t0 = time.perf_counter()
    async with sess.post(url + "/v1/audio/speech", json=body) as r:
        data = await r.read()
        return r.status, data, (time.perf_counter() - t0) * 1e3


async def inflight(sess, url):
    async with sess.get(url + "/metrics") as r:
        for line in (await r.text()).splitlines():
            if line.startswith("mm_requests_inflight"):
                return float(line.split()[-1])
    return None


async def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:8300")
    ap.add_argument("--model", default="hexgrad/Kokoro-82M")
    ap.add_argument("--out", required=True)
    ap.add_argument("--hashes")
    ap.add_argument("--overload", type=int, default=0, help="concurrent requests for the 429 test (0 = skip)")
    a = ap.parse_args()
    res = {}
    async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=600), connector=aiohttp.TCPConnector(limit=0)) as s:
        # 1. API
        api = {}
        st, d, _ = await speech(s, a.url, a.model, TEXTS[0], fmt="wav", stream=False)
        api["wav_buffered"] = {"status": st, "riff": d[:4] == b"RIFF", "data_bytes": struct.unpack("<I", d[40:44])[0] if len(d) >= 44 else None,
                               "len_ok": len(d) >= 44 and struct.unpack("<I", d[40:44])[0] == len(d) - 44}
        st, d, ms = await speech(s, a.url, a.model, TEXTS[1])
        api["pcm_stream"] = {"status": st, "samples": len(d) // 2, "ms": round(ms, 1)}
        for sp in (0.5, 2.0):
            st, d, _ = await speech(s, a.url, a.model, TEXTS[1], speed=sp)
            api[f"speed_{sp}"] = {"status": st, "samples": len(d) // 2}
        long_text = " ".join(TEXTS) * 3
        st, d, ms = await speech(s, a.url, a.model, long_text)
        api["long_text"] = {"status": st, "chars": len(long_text), "audio_s": round(len(d) / 2 / 24000, 2), "ms": round(ms, 1)}
        st, d, _ = await speech(s, a.url, a.model, TEXTS[0], voice="no_such_voice")
        api["bad_voice"] = {"status": st, "body": d[:200].decode("utf-8", "replace")}
        st, d, _ = await speech(s, a.url, a.model, "")
        api["empty_input"] = {"status": st, "body": d[:200].decode("utf-8", "replace")}
        res["api"] = api
        # 2. Cancellation
        async def abort_one(t):
            try:
                async with s.post(a.url + "/v1/audio/speech", json={"model": a.model, "input": t, "voice": "af_heart",
                                                                    "response_format": "pcm", "stream": True},
                                  timeout=aiohttp.ClientTimeout(total=0.15)) as r:
                    await r.read()
            except (asyncio.TimeoutError, aiohttp.ClientError):
                pass
        t0 = time.perf_counter()
        await asyncio.gather(*(abort_one(TEXTS[i % len(TEXTS)] * 2) for i in range(32)))
        t_abort = time.perf_counter()
        zero_ms, samples = None, []
        while time.perf_counter() - t_abort < 10:
            v = await inflight(s, a.url)
            samples.append(((time.perf_counter() - t_abort) * 1e3, v))
            if v == 0:
                zero_ms = (time.perf_counter() - t_abort) * 1e3
                break
            await asyncio.sleep(0.01)
        res["cancel"] = {"requests": 32, "abort_after_ms": 150, "inflight_zero_after_last_abort_ms": zero_ms,
                         "first_samples": samples[:5], "gate_ms": 100}
        await asyncio.sleep(2)
        # 3. Overload
        if a.overload:
            async def one(i):
                st, d, ms = await speech(s, a.url, a.model, TEXTS[i % len(TEXTS)])
                return st, ms
            out = await asyncio.gather(*(one(i) for i in range(a.overload)))
            r429 = [ms for st, ms in out if st == 429]
            res["overload"] = {"requests": a.overload, "ok": sum(1 for st, _ in out if st == 200), "429": len(r429),
                               "max_429_ms": round(max(r429), 2) if r429 else None,
                               "p50_429_ms": round(sorted(r429)[len(r429) // 2], 2) if r429 else None,
                               "other": sorted({st for st, _ in out if st not in (200, 429)}), "gate_ms": 10}
        # 4. Determinism hashes
        if a.hashes:
            hs = []
            for t in TEXTS:
                st, d, _ = await speech(s, a.url, a.model, t)
                hs.append(hashlib.sha256(d).hexdigest())
            open(a.hashes, "w").write("\n".join(hs) + "\n")
            res["hashes"] = a.hashes
    open(a.out, "w").write(json.dumps(res, indent=1))
    print(json.dumps(res))


if __name__ == "__main__":
    asyncio.run(main())
