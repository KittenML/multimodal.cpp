"""Write the Multimodal.cpp Indic weight pack (.vcpk) from the pinned vendor assets.

Layout: b"VCPK0001" | uint64 header_len | JSON header | pad to 4096 | tensors (each 256-B aligned, fp32, row-major).
Header: {"tensors": {name: {"offset", "shape", "dtype"}}, "meta": {...}}.
Engine layouts (row-major; linear weights keep the PyTorch [out, in] layout):
  fe.window[400] fe.melfb[257,80] (+ meta preemph/guard/std_eps/hop)
  pre.c0.w[256,9] pre.c0.b; pre.c2.w[256,9] pre.c2.b; pre.c3.w[256,256] pre.c3.b; pre.c5.*; pre.c6.*
  pre.out.w[1024,2560] with input columns permuted from NeMo (c*10+f) to the engine's channel-last (f*256+c)
  L{i}.{ln_ff1,ln_att,ln_conv,ln_ff2,ln_out}.{w,b}; L{i}.ff1.{w1,b1,w2,b2}; L{i}.ff2.*; L{i}.qkv.{w[3072,1024],b[3072]}
  L{i}.o.{w,b}; L{i}.pos.w[1024,1024]; L{i}.pos_u[8,128]; L{i}.pos_v[8,128]
  L{i}.pw1.{w[2048,1024],b}; L{i}.dw.{w[1024,9],b}; L{i}.pw2.{w[1024,1024],b}
  pe[9999,1024]; ctc.w[5633,1024]; ctc.b[5633]; masks as meta (language -> 257 global columns)
  meta.vocab: language -> 257 SentencePiece pieces (local ids; blank 256), so the plugin needs only the pack.
  RNNT (same layouts as the indic-cuda plugin, copied bit-exactly from the vendor ONNX initializers):
  rnnt.embed[5633,640] (rows 0..256 are read with local ids, vendor semantics); rnnt.lstm{0,1}.{W,R}[2560,640]
  gates i,o,f,c (ONNX order); rnnt.lstm{0,1}.{Wb,Rb}[2560]; rnnt.joint_enc.w[1024,640] / .b[640];
  rnnt.joint_pred.w[640,640] / .b[640] ([in, out], y = x @ W + b); rnnt.post.<lang>.w[640,257] / .b[257]
Usage: python make_pack.py ASSETS_DIR OUT.vcpk
"""
import hashlib
import json
import struct
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'spec'))
import fastconformer as fc  # noqa: E402

assets, out = Path(sys.argv[1]), Path(sys.argv[2])
A = assets / 'assets'
st = fc.onnx_encoder_state(str(A / 'encoder.onnx'))
T: dict[str, np.ndarray] = {}

pre = torch.jit.load(str(A / 'preprocessor.ts'), map_location='cpu')
_, c = pre.code_with_constants
assert int(c.c0) == 160 and int(c.c1) == 1
T['fe.window'] = c.c3.numpy().astype(np.float32)
T['fe.melfb'] = c.c4.numpy().astype(np.float32)
fe_meta = {'hop': 160, 'n_fft': 512, 'win': 400, 'preemph': float(c.c2), 'log_guard': float(c.c5), 'std_eps': float(c.c6),
           'pad': 'reflect 256', 'window': 'hann(400, symmetric), centred in 512 (offset 56)'}

for i in (0, 2, 5):
    T[f'pre.c{i}.w'] = st[f'pre_encode.conv.{i}.weight'].reshape(256, 9)
    T[f'pre.c{i}.b'] = st[f'pre_encode.conv.{i}.bias']
for i in (3, 6):
    T[f'pre.c{i}.w'] = st[f'pre_encode.conv.{i}.weight'].reshape(256, 256)
    T[f'pre.c{i}.b'] = st[f'pre_encode.conv.{i}.bias']
w = st['pre_encode.out.weight']                       # [1024, 2560], input index c*10+f
T['pre.out.w'] = np.ascontiguousarray(w.reshape(1024, 256, 10).transpose(0, 2, 1).reshape(1024, 2560))
T['pre.out.b'] = st['pre_encode.out.bias']

for L in range(24):
    p = f'layers.{L}.'
    for a, b in (('ln_ff1', 'norm_feed_forward1'), ('ln_att', 'norm_self_att'), ('ln_conv', 'norm_conv'),
                 ('ln_ff2', 'norm_feed_forward2'), ('ln_out', 'norm_out')):
        T[f'L{L}.{a}.w'], T[f'L{L}.{a}.b'] = st[p + b + '.weight'], st[p + b + '.bias']
    for a, b in (('ff1', 'feed_forward1'), ('ff2', 'feed_forward2')):
        T[f'L{L}.{a}.w1'], T[f'L{L}.{a}.b1'] = st[p + b + '.linear1.weight'], st[p + b + '.linear1.bias']
        T[f'L{L}.{a}.w2'], T[f'L{L}.{a}.b2'] = st[p + b + '.linear2.weight'], st[p + b + '.linear2.bias']
    sa = p + 'self_attn.'
    T[f'L{L}.qkv.w'] = np.concatenate([st[sa + f'linear_{x}.weight'] for x in 'qkv'], 0)
    T[f'L{L}.qkv.b'] = np.concatenate([st[sa + f'linear_{x}.bias'] for x in 'qkv'], 0)
    T[f'L{L}.o.w'], T[f'L{L}.o.b'] = st[sa + 'linear_out.weight'], st[sa + 'linear_out.bias']
    T[f'L{L}.pos.w'] = st[sa + 'linear_pos.weight']
    T[f'L{L}.pos_u'], T[f'L{L}.pos_v'] = st[sa + 'pos_bias_u'], st[sa + 'pos_bias_v']
    cv = p + 'conv.'
    T[f'L{L}.pw1.w'], T[f'L{L}.pw1.b'] = st[cv + 'pointwise_conv1.weight'].reshape(2048, 1024), st[cv + 'pointwise_conv1.bias']
    T[f'L{L}.dw.w'], T[f'L{L}.dw.b'] = st[cv + 'depthwise_conv.weight'].reshape(1024, 9), st[cv + 'depthwise_conv.bias']
    T[f'L{L}.pw2.w'], T[f'L{L}.pw2.b'] = st[cv + 'pointwise_conv2.weight'].reshape(1024, 1024), st[cv + 'pointwise_conv2.bias']
T['pe'] = st['pe'].reshape(-1, 1024)
cw, cb = fc.onnx_ctc_state(str(A / 'ctc_decoder.onnx'))
T['ctc.w'], T['ctc.b'] = cw, cb

masks = json.loads((A / 'language_masks.json').read_text())
langs = {k: [i for i, keep in enumerate(v) if keep] for k, v in masks.items()}
vocab = json.loads((A / 'vocab.json').read_text())
assert set(vocab) >= set(langs) and all(len(vocab[k]) == 257 for k in langs), 'vocab.json: 257 pieces per language'

# RNNT decoder, joint and per-language post nets (node names as read by the indic-cuda exporter)
import onnx  # noqa: E402
from onnx import numpy_helper  # noqa: E402


def node_inputs(model):
    g = model.graph
    inits = {i.name: i for i in g.initializer}
    consts = {n.output[0]: n.attribute[0].t for n in g.node
              if n.op_type == 'Constant' and n.attribute and n.attribute[0].name == 'value'}
    out = {}
    for n in g.node:
        out[n.name] = [numpy_helper.to_array(inits[x], base_dir=str(A)) if x in inits else
                       numpy_helper.to_array(consts[x], base_dir=str(A)) if x in consts else None for x in n.input]
    return out


dn = node_inputs(onnx.load(str(A / 'rnnt_decoder.onnx')))
T['rnnt.embed'] = dn['/embed/Gather'][0]
for li, node in enumerate(['/dec_rnn/lstm/LSTM', '/dec_rnn/lstm/LSTM_1']):
    W_, R_, B_ = dn[node][1], dn[node][2], dn[node][3]
    T[f'rnnt.lstm{li}.W'], T[f'rnnt.lstm{li}.R'] = W_[0], R_[0]
    T[f'rnnt.lstm{li}.Wb'], T[f'rnnt.lstm{li}.Rb'] = B_[0, :2560].copy(), B_[0, 2560:].copy()
for name in ('joint_enc', 'joint_pred'):
    mn = node_inputs(onnx.load(str(A / f'{name}.onnx')))
    T[f'rnnt.{name}.w'], T[f'rnnt.{name}.b'] = mn['/MatMul'][1], mn['/Add'][0]
for lang in sorted(langs):
    mn = node_inputs(onnx.load(str(A / f'joint_post_net_{lang}.onnx')))
    T[f'rnnt.post.{lang}.w'], T[f'rnnt.post.{lang}.b'] = mn['/MatMul'][1], mn['/Add'][0]
assert T['rnnt.lstm0.W'].shape == (2560, 640) and T['rnnt.joint_enc.w'].shape == (1024, 640)
assert all(T[f'rnnt.post.{k}.w'].shape == (640, 257) for k in langs)

header = {'tensors': {}, 'meta': {'model': 'ai4bharat/indic-conformer-600m-multilingual', 'revision': '2a77d305038dfc502fd9464e7d028b90381976cb',
                                   'frontend': fe_meta, 'languages': langs, 'vocab': {k: vocab[k] for k in sorted(langs)},
                                   'blank_local': 256, 'xscale': 32.0, 'ln_eps': 1e-5,
                                   'rnnt': {'lstm': 640, 'layers': 2, 'gate_order': 'iofc', 'sos_local': 256,
                                            'max_symbols_per_frame': 10}}}
off = 0
blobs = []
for k, v in T.items():
    v = np.ascontiguousarray(v, dtype=np.float32)
    header['tensors'][k] = {'offset': off, 'shape': list(v.shape), 'dtype': 'f32'}
    blobs.append((off, v))
    off += (v.nbytes + 255) // 256 * 256
hj = json.dumps(header, ensure_ascii=False).encode()
data_start = (16 + len(hj) + 4095) // 4096 * 4096
header['data_start'] = data_start
hj = json.dumps(header, ensure_ascii=False).encode()
assert 16 + len(hj) <= data_start
h = hashlib.sha256()
with out.open('wb') as f:
    f.write(b'VCPK0001' + struct.pack('<Q', len(hj)) + hj)
    f.write(b'\0' * (data_start - 16 - len(hj)))
    for o, v in blobs:
        f.seek(data_start + o)
        f.write(v.tobytes())
    f.truncate(data_start + off)
with out.open('rb') as f:
    while b := f.read(1 << 24):
        h.update(b)
print(json.dumps({'pack': str(out), 'bytes': data_start + off, 'tensors': len(T), 'sha256': h.hexdigest()}))
