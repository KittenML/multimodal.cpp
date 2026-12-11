#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only (Multimodal.cpp GPL build; Sano plugin)
"""Render the pinned numpy reference (sanotts c1fc3589, espeak G2P) for a JSONL
fixture set and dump goldens: ids, durations, latent stats, float audio, PCM16.

Run inside the reference env with OPENBLAS_NUM_THREADS=1:
  envs/sano/bin/python tools/ref_golden.py --voice-dir ... --fixtures f.jsonl --out DIR [--limit N]
PCM16 uses the board worker's conversion: clip(rint(float64(x) * 32768), -32768, 32767).
"""
import argparse
import json
from pathlib import Path

import numpy as np


def pcm16(x):
    return np.clip(np.rint(np.asarray(x, dtype=np.float64) * 32768.0), -32768, 32767).astype("<i2")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--voice-dir", required=True)
    p.add_argument("--fixtures", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--save-float", action="store_true")
    a = p.parse_args()
    import sanotts
    from sanotts import frontend, models
    synth = sanotts.Synthesizer(voice="amy", voice_dir=a.voice_dir, piperlite_g2p="espeak")
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    rows = [json.loads(l) for l in Path(a.fixtures).read_text().splitlines() if l.strip()]
    if a.limit:
        rows = rows[:a.limit]
    index = []
    for row in rows:
        ids = frontend.text_to_phoneme_ids(row["text"], synth.phoneme_table)
        ids = np.asarray(ids, dtype=np.int64)
        dur = models.duration_forward(synth._duration_tensors, synth._duration_config, ids,
                                      length_scale=synth.pack.duration_length_scale)
        latent = models.acoustic_forward(synth._acoustic_tensors, synth._acoustic_config, ids, dur)
        audio = models.decoder_forward(synth._decoder_tensors, synth._decoder_config, latent)
        audio = np.clip(audio, -1.0, 1.0).astype(np.float32)
        # Cross-check against the public API on the same text.
        api = synth.synthesize(row["text"]).audio
        if not np.array_equal(api, audio):
            raise SystemExit("decomposed reference differs from Synthesizer.synthesize for " + row["id"])
        pcm16(audio).tofile(out / f'{row["id"]}.pcm16')
        (out / f'{row["id"]}.ids').write_text(" ".join(map(str, ids.tolist())) + "\n")
        (out / f'{row["id"]}.dur').write_text(" ".join(map(str, dur.tolist())) + "\n")
        np.asarray(latent, dtype="<f4").tofile(out / f'{row["id"]}.latent.f32')
        if a.save_float:
            audio.astype("<f4").tofile(out / f'{row["id"]}.f32')
        index.append({"id": row["id"], "text": row["text"], "ids": ids.tolist(), "durations": dur.tolist(),
                      "frames": int(dur.sum()), "samples": int(audio.shape[0])})
    (out / "index.json").write_text(json.dumps(index) + "\n")
    print(json.dumps({"rendered": len(index), "out": str(out)}))


if __name__ == "__main__":
    main()
