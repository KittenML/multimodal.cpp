#!/usr/bin/env python3
"""Build the MOSS-Nano codec decoder pack (VCPK) from the vendor ONNX decode_step graph.

Source: moss_audio_tokenizer_decode_step.onnx (+ moss_audio_tokenizer_decode_shared.data), the fp32 graph the
vendor CPU reference streams with. Weights are copied bit-for-bit (fp32); nothing is folded or re-rounded.

Pack entries (all float32, row-major):
  q.cb.{i}   [1024, 8]   codebook i            q.w.{i} [512, 8]   q.b.{i} [512]   (1x1 conv out_proj of codebook i)
  q.out.w    [768, 512]  quantizer output_proj (1x1 conv)       q.out.b [768]
  s{s}.in    [in, 256]   stage input_proj (MatMul B)            s{s}.out [256, out]
  s{s}.l{j}.{ln1.w, ln1.b, qkv[256,768], o[256,256], ls1, ln2.w, ln2.b, fc1[256,1024], fc2[1024,256], ls2}
"""
import argparse, hashlib, json, struct, sys
import numpy as np
import onnx
from onnx import numpy_helper

STAGES = [(192, 768, 4), (384, 768, 2), (384, 768, 2), (384, 240, 4)]   # in_dim, out_dim, layers
DEC_IDX = [1, 3, 5, 7]                                                  # model.decoder.<idx>.transformer


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--onnx', required=True, help='moss_audio_tokenizer_decode_step.onnx')
    p.add_argument('--out', required=True)
    a = p.parse_args()
    m = onnx.load(a.onnx, load_external_data=True)
    g = m.graph
    init = {t.name: numpy_helper.to_array(t) for t in g.initializer}
    node = {n.name: n for n in g.node}
    T = {}

    def f32(x):
        x = np.asarray(x)
        assert x.dtype == np.float32, x.dtype
        return np.ascontiguousarray(x)

    # quantizer: codebooks, per-codebook 1x1 conv, output conv
    for i in range(16):
        T[f'q.cb.{i}'] = f32(init[f'model.quantizer.quantizers.{i}.codebook.weight'])
        conv = node['/out_proj/Conv' if i == 0 else f'/out_proj_{i}/Conv']
        w = f32(init[conv.input[1]]); b = f32(init[conv.input[2]])
        assert w.shape == (512, 8, 1) and b.shape == (512,), (w.shape, b.shape)
        T[f'q.w.{i}'] = np.ascontiguousarray(w[:, :, 0]); T[f'q.b.{i}'] = b
    conv = node['/output_proj/Conv']
    w = f32(init[conv.input[1]]); b = f32(init[conv.input[2]])
    assert w.shape == (768, 512, 1)
    T['q.out.w'] = np.ascontiguousarray(w[:, :, 0]); T['q.out.b'] = b

    def mm(name, shape):
        n = node[name]
        w = f32(init[n.input[1]])
        assert w.shape == shape, (name, w.shape, shape)
        return w

    gl = 0  # global layer index (onnx node suffix)
    for s, (din, dout, nl) in enumerate(STAGES):
        T[f's{s}.in'] = mm('/input_proj/MatMul' if s == 0 else f'/input_proj_{s}/MatMul', (din, 256))
        T[f's{s}.out'] = mm(f'/output_proj_{s + 1}/MatMul', (256, dout))
        for j in range(nl):
            sfx = '' if gl == 0 else f'_{gl}'
            pre = f'model.decoder.{DEC_IDX[s]}.transformer.layers.{j}.'
            L = f's{s}.l{j}.'
            T[L + 'ln1.w'] = f32(init[pre + 'norm1.weight']); T[L + 'ln1.b'] = f32(init[pre + 'norm1.bias'])
            T[L + 'ln2.w'] = f32(init[pre + 'norm2.weight']); T[L + 'ln2.b'] = f32(init[pre + 'norm2.bias'])
            T[L + 'ls1'] = f32(init[pre + 'layer_scale_1.scale']); T[L + 'ls2'] = f32(init[pre + 'layer_scale_2.scale'])
            T[L + 'qkv'] = mm(f'/in_proj{sfx}/MatMul', (256, 768))
            T[L + 'o'] = mm(f'/out_proj_{16 + gl}/MatMul', (256, 256))
            T[L + 'fc1'] = mm(f'/ffn/ffn.0{sfx}/MatMul', (256, 1024))
            T[L + 'fc2'] = mm(f'/ffn/ffn.2{sfx}/MatMul', (1024, 256))
            # the layer-scale Mul and norm nodes must reference exactly these initialisers
            gl += 1
    assert gl == 12

    names = list(T)
    hdr = 16 + len(names) * (64 + 4 + 4 + 32 + 8 + 8)
    off = (hdr + 63) // 64 * 64
    entries, blobs = [], []
    for nme in names:
        arr = np.ascontiguousarray(T[nme])
        shp = list(arr.shape) + [0] * (4 - arr.ndim)
        entries.append(struct.pack('<64sII4QQQ', nme.encode(), 0, arr.ndim, *shp, off, arr.nbytes))
        blobs.append((off, arr.tobytes()))
        off = (off + arr.nbytes + 63) // 64 * 64
    h = hashlib.sha256()
    with open(a.out, 'wb') as f:
        f.write(b'VCPKv001' + struct.pack('<Q', len(names)))
        for e in entries:
            f.write(e)
        for o, b in blobs:
            f.seek(o); f.write(b)
    with open(a.out, 'rb') as f:
        h.update(f.read())
    print(json.dumps({'out': a.out, 'tensors': len(names), 'sha256': h.hexdigest(),
                      'params': int(sum(np.asarray(T[n]).size for n in names))}))


if __name__ == '__main__':
    main()
