#!/usr/bin/env python3
"""Build vc_pack/ for the Multimodal.cpp Indic CPU engine from the pinned vendor assets.

Run on the rented host in the vendor environment (torch 2.5.1 CPU, the pinned assets):
  python prepare_pack.py --assets path/to/indic-assets --lang hi [--inspect]

Writes <assets>/vc_pack/{vocab_<lang>.txt, mask_<lang>.txt, fbank.bin, fbank.json,
preprocessor_code.txt}. Constants come from the vendor TorchScript preprocessor's own
buffers, never re-derived.
"""
import argparse
import json
import struct
from pathlib import Path

import numpy as np
import torch


def esc(s):
    return s.replace("\\", "\\\\").replace("\n", "\\n")


def find(module, names):
    for n in names:
        try:
            v = getattr(module, n)
            if v is not None:
                return v
        except Exception:
            pass
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--assets", type=Path, required=True)
    ap.add_argument("--lang", default="hi")
    ap.add_argument("--inspect", action="store_true")
    a = ap.parse_args()
    out = a.assets / "vc_pack"
    out.mkdir(exist_ok=True)

    vocab = json.loads((a.assets / "assets/vocab.json").read_text())[a.lang]
    masks = json.loads((a.assets / "assets/language_masks.json").read_text())[a.lang]
    m = np.asarray(masks)
    idx = np.nonzero(m)[0] if m.dtype == bool else m.astype(np.int64)
    (out / f"vocab_{a.lang}.txt").write_text("".join(esc(v) + "\n" for v in vocab))
    (out / f"mask_{a.lang}.txt").write_text("".join(f"{int(i)}\n" for i in idx))
    print(json.dumps({"vocab": len(vocab), "mask_kind": str(m.dtype), "mask_cols": int(len(idx)),
                      "mask_first": [int(x) for x in idx[:3]], "mask_last": int(idx[-1])}))

    pre = torch.jit.load(str(a.assets / "assets/preprocessor.ts"), map_location="cpu").eval()
    code = [f"## top\n{pre.code}"]
    for name, sub in pre.named_modules():
        if name:
            try:
                code.append(f"## {name}\n{sub.code}")
            except Exception as e:  # noqa: BLE001
                code.append(f"## {name}: no code ({e})")
    bufs = {n: (tuple(b.shape), str(b.dtype)) for n, b in pre.named_buffers()}
    attrs = {}
    for name, sub in pre.named_modules():
        for key in ["n_fft", "hop_length", "win_length", "nfilt", "preemph", "log_zero_guard_value",
                    "log_zero_guard_type", "pad_to", "pad_value", "normalize", "mag_power", "dither",
                    "exact_pad", "stft_pad_amount", "frame_splicing", "use_grads", "log", "max_length",
                    "sample_rate", "n_window_size", "n_window_stride", "training"]:
            try:
                v = getattr(sub, key)
                if isinstance(v, (int, float, str, bool)) or v is None:
                    attrs[f"{name}.{key}"] = v
            except Exception:
                pass
    (out / "preprocessor_code.txt").write_text("\n\n".join(code) + "\n\nBUFFERS " + json.dumps(bufs)
                                               + "\nATTRS " + json.dumps(attrs, default=str) + "\n")
    print(json.dumps({"buffers": bufs, "attrs": attrs}, default=str))
    if a.inspect:
        return

    # The vendor preprocessor is a torchaudio-style TorchScript graph whose constants are
    # c0 hop, c1 1, c2 preemph, c3 window, c4 mel matrix [n_freq x n_mels], c5 log guard, c6 std eps
    # (checked against the printed code in preprocessor_code.txt).
    code_text, cmap = pre.code_with_constants
    c = cmap.const_mapping
    for needle in ('torch.stft(input2, 512, 160, 400, CONSTANTS.c3, False, True, True)',
                   'torch.pad(input0, [256, 256], "reflect")', 'torch.add(features, CONSTANTS.c5)',
                   'torch.add(stds, CONSTANTS.c6)', 'torch.mul(torch.slice(_1, 1, 0, -1), CONSTANTS.c2)',
                   'torch.clamp(torch.div(_14, _15), 5.9604644775390625e-08)'):
        assert needle in code_text, needle
    n_fft, hop, win_length = 512, int(c["c0"].item()), 400
    window = c["c3"].detach().float().numpy().reshape(-1)
    assert window.size == win_length
    full = np.zeros(n_fft, np.float32)
    left = (n_fft - window.size) // 2
    full[left:left + window.size] = window
    fb = c["c4"].detach().float().numpy().T.copy()  # [n_mels, n_freq]
    assert fb.shape == (80, n_fft // 2 + 1)
    preemph, guard, std_eps = float(c["c2"].item()), float(c["c5"].item()), float(c["c6"].item())
    pad_to, pad_value, normalize = 0, 0.0, "per_feature"
    header = b"VCFBANK1" + struct.pack("<6i4f", n_fft, hop, win_length, fb.shape[0], pad_to, 1,
                                       preemph, guard, pad_value, std_eps)
    (out / "fbank.bin").write_bytes(header + full.astype("<f4").tobytes() + fb.astype("<f4").tobytes())
    meta = {"n_fft": n_fft, "hop": hop, "win_length": win_length, "n_mels": int(fb.shape[0]),
            "pad_to": pad_to, "pad_value": pad_value, "normalize": normalize, "preemph": preemph,
            "log_guard": guard, "std_eps": std_eps, "window_len": int(window.size),
            "window": "c3 (symmetric Hann 400), zero-padded to 512, centred", "stft_pad": "reflect 256",
            "var_clamp_min": 5.9604644775390625e-08}
    (out / "fbank.json").write_text(json.dumps(meta, indent=1, default=str) + "\n")
    print(json.dumps(meta, default=str))


if __name__ == "__main__":
    main()
