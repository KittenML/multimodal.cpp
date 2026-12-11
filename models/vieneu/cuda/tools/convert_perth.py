"""Export the resemble-perth 1.0.1 (MIT) implicit watermarker's encoder for the native port (tool only).
  python convert_perth.py --out path/to/perth.bin    (vendor venv)
Format: b'VNPT' u32 version=1 u32 nlayers, then per layer: i32 out, i32 in, i32 k, i32 act, f32 W[out][in][k], f32 b[out];
then the hparams as JSON (u32 length + bytes)."""
import argparse, json, struct
import numpy as np
import perth
ap = argparse.ArgumentParser(); ap.add_argument('--out', required=True); a = ap.parse_args()
wm = perth.PerthImplicitWatermarker(device='cpu')
net = wm.perth_net
layers = list(net.encoder.layers)
with open(a.out, 'wb') as f:
    f.write(b'VNPT' + struct.pack('<II', 1, len(layers)))
    for L in layers:
        w = L.conv.weight.detach().float().numpy(); b = L.conv.bias.detach().float().numpy()
        f.write(struct.pack('<iiii', w.shape[0], w.shape[1], w.shape[2], 1 if L.act else 0))
        f.write(np.ascontiguousarray(w, dtype='<f4').tobytes()); f.write(np.ascontiguousarray(b, dtype='<f4').tobytes())
    hp = dict(net.hp._asdict()); hp['subband'] = int(net.subband)
    hj = json.dumps(hp).encode(); f.write(struct.pack('<I', len(hj))); f.write(hj)
print(json.dumps({'layers': len(layers), 'subband': int(net.subband), 'hp': net.hp._asdict()}))
