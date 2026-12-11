#!/usr/bin/env python3
"""Dump vendor TorchScript features for WAV files to npz (audio_signal, length). Vendor venv only.
usage: dump_features.py --assets A --out DIR wav..."""
import argparse, os
from pathlib import Path
os.environ["CUDA_VISIBLE_DEVICES"] = ""
import numpy as np, soundfile as sf, torch
ap = argparse.ArgumentParser(); ap.add_argument("--assets", type=Path, required=True); ap.add_argument("--out", type=Path, required=True)
ap.add_argument("wavs", nargs="+", type=Path); a = ap.parse_args()
torch.set_num_threads(1)
pre = torch.jit.load(str(a.assets / "assets/preprocessor.ts"), map_location="cpu").eval()
a.out.mkdir(parents=True, exist_ok=True)
for w in a.wavs:
    pcm, sr = sf.read(str(w), dtype="int16")
    x = torch.from_numpy(pcm.astype(np.float32) / 32768).unsqueeze(0)
    with torch.inference_mode():
        f, ln = pre(input_signal=x, length=torch.tensor([x.shape[-1]]))
    np.savez(a.out / (w.stem + ".npz"), audio_signal=f.numpy(), length=ln.numpy().astype(np.int64))
    print(w.stem, tuple(f.shape), int(ln[0]))
