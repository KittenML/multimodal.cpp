#!/usr/bin/env python3
"""SANO-23 HIP arm: export the GPU part of SanoTTS (frame stage + decoder) as ONNX for MIGraphX, starting at the
same frame input the Multimodal.cpp HIP kernels consume: frame_input [B,67,F] (64 channels of length-regulated token
context + 3 frame features, computed by the shared host stages) and frame_mask [B,1,F] -> audio [B,F*256] (tanh
output, masked/padded rows exact because every k>1 conv input is multiplied by the mask, as in sano-cuda's export).
Uses sano-cuda's export_onnx.py (copied read-only, same directory) for the module definitions.
  export_frame.py --pack PACK --out DIR [--opset 17]
"""
import argparse
import sys
from pathlib import Path

import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
import export_onnx as ex  # noqa: E402


class FrameGraph(torch.nn.Module):
    def __init__(self, ac, int16=False):
        super().__init__()
        self.ac = ac
        self.int16 = int16

    def forward(self, frame_input, frame_mask):
        ac = self.ac
        y = ac.fin(frame_input)
        for b in ac.fblocks:
            y = b(y, frame_mask)
        y = ac.lat(y)
        m = frame_mask
        y = ac.pre(y * m)
        strides, pads = (8, 8, 4), (4, 4, 2)
        for s in range(3):
            y = ex.lrelu(y * m, 0.1)
            y = F.conv_transpose1d(y, ac.ups[s], ac.upb[s], stride=strides[s], padding=pads[s])
            m = ac.up_mask(m, strides[s])
            y = ac.banks[s](y, m)
        y = ex.lrelu(y * m, 0.01)
        y = torch.tanh(ac.post(y))
        y = y[:, 0, :]
        if self.int16:  # the engine's PCM encoding in-graph: rint(clamp(y, -1, 1) * 32767) (Round = half to even)
            y = torch.round(torch.clamp(y, -1.0, 1.0) * 32767.0).to(torch.int16)
        return y


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--pack', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--opset', type=int, default=17)
    ap.add_argument('--int16', action='store_true', help='output int16 PCM (sano_frame_i16.onnx)')
    a = ap.parse_args()
    _, ac, _ = ex.build(a.pack)
    g = FrameGraph(ac, a.int16).eval()
    name = 'sano_frame_i16.onnx' if a.int16 else 'sano_frame.onnx'
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    x = torch.zeros(2, 67, 40)
    m = torch.ones(2, 1, 40)
    torch.onnx.export(g, (x, m), str(out / name), opset_version=a.opset, dynamo=False,
                      input_names=['frame_input', 'frame_mask'], output_names=['audio'],
                      dynamic_axes={'frame_input': {0: 'B', 2: 'F'}, 'frame_mask': {0: 'B', 2: 'F'},
                                    'audio': {0: 'B', 1: 'S'}})
    print(out / name)


if __name__ == '__main__':
    main()
