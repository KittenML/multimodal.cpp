#!/usr/bin/env python3
"""Write the phone fixture file (IPHF v1) from the board's fleurs-hi-128 fixtures (no third-party deps).

Layout: b"IPHF", u32 count, then per clip: u32 id_len, id (utf-8), u32 n_samples, int16[n] (16 kHz mono).
Clips are taken in fixtures.jsonl order starting at --start: clip 0 = cold, 1..warm = warmup, rest = timed.
Also writes <out>.json with ids, durations and reference texts.
  python make_fixtures.py --root fixtures/fleurs-hi-128 --count 27 --out fx27.bin
"""
import argparse, json, struct, wave
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("--root", type=Path, required=True)
ap.add_argument("--count", type=int, default=27)
ap.add_argument("--start", type=int, default=0)
ap.add_argument("--out", type=Path, required=True)
a = ap.parse_args()
rows = [json.loads(l) for l in (a.root / "fixtures.jsonl").read_text().splitlines() if l.strip()][a.start:a.start + a.count]
meta = []
with open(a.out, "wb") as f:
    f.write(b"IPHF" + struct.pack("<I", len(rows)))
    for r in rows:
        with wave.open(str(a.root / r["audio_path"]), "rb") as w:
            assert w.getframerate() == 16000 and w.getnchannels() == 1 and w.getsampwidth() == 2
            pcm = w.readframes(w.getnframes())
        idb = r["id"].encode()
        f.write(struct.pack("<I", len(idb)) + idb + struct.pack("<I", len(pcm) // 2) + pcm)
        meta.append({"id": r["id"], "duration_s": r["duration_s"], "text": r["text"], "audio_sha256": r["audio_sha256"]})
Path(str(a.out) + ".json").write_text(json.dumps(meta, ensure_ascii=False, indent=0))
print(json.dumps({"out": str(a.out), "clips": len(rows), "audio_s": round(sum(m["duration_s"] for m in meta), 2),
                  "timed_s_after_3": round(sum(m["duration_s"] for m in meta[3:]), 2)}))
