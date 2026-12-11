"""Production-decoding parity check for the whisper-turbo CUDA plugin (WHISPER-26): long-form seek loop, segment
timestamps, temperature fallback, language detection, against openai-whisper transcribe() (board pin, fp16 weights
with fp32 LayerNorm) on the same audio.

  make-long : long-form WAVs from LibriSpeech test-clean (consecutive utterances of one chapter, board ids excluded)
  ref       : openai-whisper transcribe() with the production options (or --board) -> JSON
  serve     : the same files through an OpenAI-compatible server (verbose_json) -> JSON
  compare   : text / segment / token identity and WER vs ground truth (EnglishTextNormalizer)
Run on a rented host only (never on the laptop).
"""
import argparse
import asyncio
import io
import json
import time
import wave
from pathlib import Path

import numpy as np

PROD = dict(beam_size=5, best_of=5, temperature=(0.0, 0.2, 0.4, 0.6, 0.8, 1.0), compression_ratio_threshold=2.4,
            logprob_threshold=-1.0, no_speech_threshold=0.6, condition_on_previous_text=True, word_timestamps=False)
BOARD = dict(beam_size=5, temperature=0.0, condition_on_previous_text=False, word_timestamps=False,
             without_timestamps=True, compression_ratio_threshold=None, logprob_threshold=None, no_speech_threshold=None)


def read_wav(p):
    with wave.open(str(p), "rb") as w:
        assert w.getframerate() == 16000 and w.getsampwidth() == 2 and w.getnchannels() == 1, p
        return np.frombuffer(w.readframes(w.getnframes()), dtype="<i2")


def write_wav(p, pcm):
    with wave.open(str(p), "wb") as w:
        w.setnchannels(1); w.setsampwidth(2); w.setframerate(16000); w.writeframes(pcm.astype("<i2").tobytes())


def make_long(a):
    rows = [json.loads(l) for l in open(a.source)]
    excl = set()
    for f in a.exclude:
        excl |= {json.loads(l)["id"] for l in open(f)}
    base = Path(a.source).parent
    chapters = {}
    for r in rows:
        if r["id"] in excl:
            continue
        spk, chap, _ = r["id"].split("-")
        chapters.setdefault((spk, chap), []).append(r)
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    man = []
    rng = np.random.default_rng(0)
    keys = sorted(chapters)
    rng.shuffle(keys)
    for spk, chap in keys:
        if len(man) >= a.n:
            break
        utts = sorted(chapters[(spk, chap)], key=lambda r: r["id"])
        target = float(rng.uniform(a.min_s, a.max_s))
        pcm, text, ids = [], [], []
        dur = 0.0
        for r in utts:
            p = Path(r.get("resolved_audio_path") or r["audio_path"])
            p = p if p.is_absolute() else base / p
            x = read_wav(p)
            pcm.append(x); text.append(r["text"]); ids.append(r["id"]); dur += len(x) / 16000
            if dur >= target:
                break
        if dur < a.min_s:
            continue
        name = f"long-{spk}-{chap}"
        write_wav(out / f"{name}.wav", np.concatenate(pcm))
        man.append({"id": name, "audio_path": str(out / f"{name}.wav"), "text": " ".join(text), "duration_s": dur, "utterances": ids})
    # edge cases: 5 s of digital silence (no-speech), a 30.5 s file (2 windows), a short clip as float WAV-equivalent
    write_wav(out / "silence-5s.wav", np.zeros(80000, dtype=np.int16))
    man.append({"id": "silence-5s", "audio_path": str(out / "silence-5s.wav"), "text": "", "duration_s": 5.0, "utterances": []})
    with open(out / "manifest.jsonl", "w") as f:
        for m in man:
            f.write(json.dumps(m) + "\n")
    print(json.dumps({"files": len(man), "total_s": round(sum(m["duration_s"] for m in man), 1)}))


def ref(a):
    import torch
    import whisper
    model = whisper.load_model(a.checkpoint, device="cuda")
    model.half()
    for m in model.modules():
        if isinstance(m, whisper.model.LayerNorm):
            m.float()
    model.eval()
    opts = dict(BOARD if a.board else PROD)
    rows = [json.loads(l) for l in open(a.manifest)]
    rows = rows[: a.limit] if a.limit else rows
    out = []
    for r in rows:
        audio = read_wav(r["audio_path"]).astype(np.float32) / 32768
        t0 = time.perf_counter()
        with torch.inference_mode():
            item = model.transcribe(audio, language=a.language or None, task="transcribe", fp16=True, verbose=None,
                                    initial_prompt=a.prompt or None, **opts)
        out.append({"id": r["id"], "seconds": time.perf_counter() - t0, "text": item["text"], "language": item["language"],
                    "segments": [{k: s[k] for k in ("id", "seek", "start", "end", "text", "tokens", "temperature",
                                                    "avg_logprob", "compression_ratio", "no_speech_prob")}
                                 for s in item["segments"]]})
        print(r["id"], round(out[-1]["seconds"], 2), len(item["segments"]), flush=True)
    Path(a.out).write_text(json.dumps(out, indent=1))


async def serve_async(a):
    import aiohttp
    rows = [json.loads(l) for l in open(a.manifest)]
    rows = rows[: a.limit] if a.limit else rows
    sem = asyncio.Semaphore(a.concurrency)
    out = [None] * len(rows)

    async def one(k, r, session):
        async with sem:
            form = aiohttp.FormData()
            form.add_field("model", a.model)
            if a.language:
                form.add_field("language", a.language)
            form.add_field("response_format", "verbose_json")
            form.add_field("temperature", "0")
            if a.control:
                form.add_field("control", a.control)
            if a.prompt:
                form.add_field("prompt", a.prompt)
            form.add_field("file", open(r["audio_path"], "rb").read(), filename=r["id"] + ".wav", content_type="audio/wav")
            t0 = time.perf_counter()
            async with session.post(a.endpoint, data=form) as resp:
                body = await resp.text()
                dt = time.perf_counter() - t0
            if resp.status != 200:
                out[k] = {"id": r["id"], "status": resp.status, "error": body[:500]}
                return
            j = json.loads(body)
            out[k] = {"id": r["id"], "seconds": dt, "text": j.get("text", ""), "language": j.get("language"), "segments": j.get("segments", [])}
            print(r["id"], round(dt, 2), len(out[k]["segments"]), flush=True)

    async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=3600)) as session:
        await asyncio.gather(*(one(k, r, session) for k, r in enumerate(rows)))
    Path(a.out).write_text(json.dumps(out, indent=1))


def wer(ref_words, hyp_words):
    d = list(range(len(hyp_words) + 1))
    for i, rw in enumerate(ref_words, 1):
        prev, d[0] = d[0], i
        for j, hw in enumerate(hyp_words, 1):
            cur = min(d[j] + 1, d[j - 1] + 1, prev + (rw != hw))
            prev, d[j] = d[j], cur
    return d[len(hyp_words)], len(ref_words)


def compare(a):
    try:
        from whisper.normalizers import EnglishTextNormalizer
        norm = EnglishTextNormalizer()
    except Exception:  # noqa: BLE001
        norm = lambda s: " ".join("".join(c.lower() if c.isalnum() or c == "'" else " " for c in s).split())  # noqa: E731
    man = {json.loads(l)["id"]: json.loads(l) for l in open(a.manifest)}
    R = {r["id"]: r for r in json.loads(Path(a.ref).read_text())}
    C = {r["id"]: r for r in json.loads(Path(a.cand).read_text())}
    rows, tot = [], {"ref": [0, 0], "cand": [0, 0]}
    for k, m in man.items():
        r, c = R.get(k), C.get(k)
        if not r or not c or "error" in c:
            rows.append({"id": k, "error": (c or {}).get("error", "missing")}); continue
        g = norm(m["text"]).split()
        er, nr = wer(g, norm(r["text"]).split()); ec, _ = wer(g, norm(c["text"]).split())
        tot["ref"][0] += er; tot["ref"][1] += nr; tot["cand"][0] += ec; tot["cand"][1] += nr
        rs, cs = r["segments"], c["segments"]
        same_tok = sum(1 for x, y in zip(rs, cs) if x.get("tokens") == y.get("tokens"))
        bd = max([abs(x["start"] - y["start"]) + abs(x["end"] - y["end"]) for x, y in zip(rs, cs)] or [0.0])
        rows.append({"id": k, "dur_s": round(m["duration_s"], 1), "text_identical": r["text"] == c["text"],
                     "lang": [r.get("language"), c.get("language")], "segments": [len(rs), len(cs)],
                     "segments_token_identical": same_tok, "max_boundary_diff_s": round(bd, 3),
                     "ref_fallbacks": sum(1 for s in rs if s.get("temperature", 0) > 0),
                     "cand_fallbacks": sum(1 for s in cs if s.get("temperature", 0) > 0),
                     "wer_ref": round(er / max(nr, 1), 4), "wer_cand": round(ec / max(nr, 1), 4),
                     "sec_ref": round(r.get("seconds", 0), 2), "sec_cand": round(c.get("seconds", 0), 2)})
    summ = {"files": len(rows), "text_identical": sum(1 for r in rows if r.get("text_identical")),
            "wer_ref": round(tot["ref"][0] / max(tot["ref"][1], 1), 5), "wer_cand": round(tot["cand"][0] / max(tot["cand"][1], 1), 5),
            "errors": sum(1 for r in rows if "error" in r)}
    out = {"summary": summ, "rows": rows}
    Path(a.out).write_text(json.dumps(out, indent=1))
    print(json.dumps(summ))
    for r in rows:
        print(json.dumps(r))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    sp = ap.add_subparsers(dest="cmd", required=True)
    p = sp.add_parser("make-long"); p.add_argument("--source", required=True); p.add_argument("--exclude", nargs="*", default=[])
    p.add_argument("--out", required=True); p.add_argument("--n", type=int, default=12)
    p.add_argument("--min-s", type=float, default=45); p.add_argument("--max-s", type=float, default=240)
    p = sp.add_parser("ref"); p.add_argument("--checkpoint", required=True); p.add_argument("--manifest", required=True)
    p.add_argument("--out", required=True); p.add_argument("--language", default=""); p.add_argument("--board", action="store_true")
    p.add_argument("--prompt", default=""); p.add_argument("--limit", type=int, default=0)
    p = sp.add_parser("serve"); p.add_argument("--endpoint", default="http://127.0.0.1:8000/v1/audio/transcriptions")
    p.add_argument("--model", default="whisper-turbo"); p.add_argument("--manifest", required=True); p.add_argument("--out", required=True)
    p.add_argument("--language", default=""); p.add_argument("--concurrency", type=int, default=4); p.add_argument("--control", default="")
    p.add_argument("--prompt", default=""); p.add_argument("--limit", type=int, default=0)
    p = sp.add_parser("compare"); p.add_argument("--manifest", required=True); p.add_argument("--ref", required=True)
    p.add_argument("--cand", required=True); p.add_argument("--out", required=True)
    a = ap.parse_args()
    {"make-long": make_long, "ref": ref, "compare": compare}.get(a.cmd, lambda a: asyncio.run(serve_async(a)))(a)


if __name__ == "__main__":
    main()
