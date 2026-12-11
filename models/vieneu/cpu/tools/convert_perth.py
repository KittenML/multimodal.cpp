#!/usr/bin/env python3
"""Perth implicit watermarker (resemble-perth 1.0.1, MIT) -> perth.vcpk for the native port (../perth.cc).
Runs in the vendor venv (torch). Copies the encoder Conv1d weights bit for bit (fp32) and records the hparams."""
import argparse, json, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
import vcpk


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--out', required=True); a = ap.parse_args()
    import perth
    wm = perth.PerthImplicitWatermarker()
    net = wm.perth_net
    hp = net.hp
    assert (hp.sample_rate, hp.n_fft, hp.hop_size, hp.window_size, hp.window_fn) == (32000, 2048, 320, 2048, 'hann'), hp
    assert net.subband == 128 and hp.stft_magnitude_min == 1e-9, (net.subband, hp.stft_magnitude_min)
    T = {}
    layers = list(net.encoder.layers)
    assert len(layers) == 7
    for i, L in enumerate(layers):
        w = L.conv.weight.detach().cpu().numpy().astype(np.float32)   # [out, in, k]
        b = L.conv.bias.detach().cpu().numpy().astype(np.float32)
        assert L.conv.padding[0] == (w.shape[2] - 1) // 2 and L.conv.stride[0] == 1
        act = bool(L.act)
        if act:
            assert abs(L.act.negative_slope - 0.01) < 1e-12
        T[f'enc.{i}.w'] = w; T[f'enc.{i}.b'] = b
        T[f'enc.{i}.act'] = np.array([1 if act else 0], np.int32)
    sha = vcpk.write(a.out, T)
    print(json.dumps({'out': a.out, 'sha256': sha, 'layers': [list(T[f'enc.{i}.w'].shape) for i in range(7)]}))


if __name__ == '__main__':
    main()
