#!/usr/bin/env python3
"""Exercise synthesis and transcription in a shared multimodal-server process."""
import argparse
import asyncio, json, re, time
from pathlib import Path

import aiohttp

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("port", type=int)
parser.add_argument("count", type=int)
parser.add_argument("--fixtures", type=Path,
                    default=Path(__file__).resolve().parents[3] / "tests/fixtures/speech/open-en.jsonl")
parser.add_argument("--offset", type=int, default=0)
parser.add_argument("--tts-model", required=True)
parser.add_argument("--asr-model", required=True)
parser.add_argument("--voice")
parser.add_argument("--language", default="en")
args = parser.parse_args()
with args.fixtures.open(encoding="utf-8") as fixtures:
    FIX = [json.loads(line)["text"] for line in fixtures if line.strip()][args.offset:args.offset + args.count]
if not FIX:
    parser.error("the selected fixture range is empty")
URL = f'http://127.0.0.1:{args.port}'


NUM = "zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen seventeen eighteen nineteen twenty".split()


def norm(t, digits_to_words=False):
    w = re.sub(r"[^a-z0-9' ]+", " ", t.lower()).split()
    return [NUM[int(x)] if digits_to_words and x.isdigit() and int(x) <= 20 else x for x in w]


def wer(ref, hyp, dw=False):
    r, h = norm(ref, dw), norm(hyp, dw)
    d = list(range(len(h) + 1))
    for i in range(1, len(r) + 1):
        prev, d[0] = d[0], i
        for j in range(1, len(h) + 1):
            cur = d[j]
            d[j] = min(d[j] + 1, d[j - 1] + 1, prev + (r[i - 1] != h[j - 1]))
            prev = cur
    return d[len(h)], len(r)


async def main():
    sem_tts, sem_asr = asyncio.Semaphore(4), asyncio.Semaphore(4)
    rows = []
    async with aiohttp.ClientSession(connector=aiohttp.TCPConnector(limit=0)) as cs:
        async def one(i, text):
            async with sem_tts:
                t0 = time.perf_counter()
                body = {"model": args.tts_model, "input": text, "response_format": "wav", "seed": 3}
                if args.voice:
                    body["voice"] = args.voice
                async with cs.post(URL + '/v1/audio/speech', json=body) as r:
                    wav = await r.read(); st1 = r.status
                t1 = time.perf_counter()
            async with sem_asr:
                fd = aiohttp.FormData()
                fd.add_field("model", args.asr_model)
                fd.add_field("language", args.language)
                fd.add_field("response_format", "verbose_json")
                fd.add_field("file", wav, filename="a.wav", content_type="audio/wav")
                async with cs.post(URL + '/v1/audio/transcriptions', data=fd) as r:
                    out = await r.json(); st2 = r.status
                t2 = time.perf_counter()
            e, n = wer(text, out.get("text", ""))
            e2, _ = wer(text, out.get("text", ""), True)
            rows.append({"i": i, "tts_status": st1, "asr_status": st2, "tts_ms": (t1 - t0) * 1e3, "asr_ms": (t2 - t1) * 1e3,
                         "errors": e, "errors_numnorm": e2, "words": n, "hyp": out.get("text", "")[:200], "ref": text[:200],
                         "segments": len(out.get("segments", []))})
        t0 = time.perf_counter()
        await asyncio.gather(*[one(i, t) for i, t in enumerate(FIX)])
        wall = time.perf_counter() - t0
        async with cs.get(URL + '/metrics') as r:
            met = await r.text()
    E = sum(r["errors"] for r in rows); W = sum(r["words"] for r in rows)
    ok = all(r["tts_status"] == 200 and r["asr_status"] == 200 for r in rows)
    print(json.dumps({"test": "multi_model_tts_asr_roundtrip", "verdict": "PASS" if ok else "FAIL", "n": len(rows),
                      "wer_pooled": E / W if W else None,
                      "wer_pooled_digits_as_words": sum(r["errors_numnorm"] for r in rows) / W if W else None, "errors": E, "words": W, "wall_s": wall,
                      "worst": sorted(rows, key=lambda r: -r["errors"])[:3],
                      "completed": [l for l in met.splitlines() if l.startswith("mm_completed_total")]}))


asyncio.run(main())
