"""Export IndicConformer 600M ONNX weights into one packed FP32 file for the Multimodal.cpp Indic plugin.

Layout: 8-byte magic 'VCIW0001', u64 header length, JSON header {name: {offset, shape}}, then raw
little-endian float32 / int32 tensors, each 256-byte aligned. Linear weights are stored [in, out]
(ONNX MatMul layout, y = x @ W). Conv1d k=1 weights are transposed to the same [in, out] layout.
Every tensor is copied bit-exactly from the ONNX initializers (no arithmetic), except the fused
QKV weight/bias, which is a concatenation. Run on the rented host (needs onnx + numpy).
"""
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import onnx
from onnx import numpy_helper

LANGS = ['as', 'bn', 'brx', 'doi', 'gu', 'hi', 'kn', 'kok', 'ks', 'mai', 'ml', 'mni', 'mr', 'ne', 'or',
         'pa', 'sa', 'sat', 'sd', 'ta', 'te', 'ur']


def node_inputs(model):
    """Map node name -> list of (initializer array or None) for each input; plus constant-node outputs."""
    g = model.graph
    inits = {i.name: i for i in g.initializer}
    consts = {}
    for n in g.node:
        if n.op_type == 'Constant' and n.attribute and n.attribute[0].name == 'value':
            consts[n.output[0]] = n.attribute[0].t
    out = {}
    for n in g.node:
        arrs = []
        for x in n.input:
            if x in inits:
                arrs.append(numpy_helper.to_array(inits[x], base_dir=MODEL_DIR))
            elif x in consts:
                arrs.append(numpy_helper.to_array(consts[x], base_dir=MODEL_DIR))
            else:
                arrs.append(None)
        out[n.name] = arrs
    return out


def collect(assets):
    """All weight tensors of the vendor ONNX files: ({name: array}, xscale, att_div, depthwise pad nodes)."""
    global MODEL_DIR
    MODEL_DIR = str(assets)
    tensors = {}

    def put(name, arr):
        arr = np.ascontiguousarray(arr)
        assert arr.dtype in (np.float32, np.int32), (name, arr.dtype)
        assert np.isfinite(arr).all() if arr.dtype == np.float32 else True, name
        tensors[name] = arr

    enc = onnx.load(str(assets / 'encoder.onnx'))
    ni = node_inputs(enc)

    def w(node, idx):
        a = ni[node][idx]
        assert a is not None, (node, idx)
        return a

    # pre_encode
    for k in ['0', '2', '3', '5', '6']:
        node = f'/pre_encode/conv/conv.{k}/Conv'
        put(f'pre.conv{k}.w', w(node, 1).astype(np.float32))
        put(f'pre.conv{k}.b', w(node, 2).astype(np.float32))
    put('pre.out.w', w('/pre_encode/out/MatMul', 1))           # [2560, 1024]
    put('pre.out.b', w('/pre_encode/out/Add', 0))              # Add(bias, mm)
    xscale = float(w('/pos_enc/Mul', 1))
    pos = w('/pos_enc/Slice', 0)                                # [9999, 1024]
    put('pos.table', pos.astype(np.float32))
    att_div = None
    for i in range(24):
        p = f'/layers.{i}'
        for ln in ['norm_feed_forward1', 'norm_self_att', 'norm_conv', 'norm_feed_forward2', 'norm_out']:
            put(f'l{i}.{ln}.w', w(f'{p}/{ln}/Mul', 1))
            put(f'l{i}.{ln}.b', w(f'{p}/{ln}/Add_1', 1))
            eps = float(w(f'{p}/{ln}/Add', 1))
            assert abs(eps - 1e-5) < 1e-9, eps
        for ff in ['feed_forward1', 'feed_forward2']:
            put(f'l{i}.{ff}.w1', w(f'{p}/{ff}/linear1/MatMul', 1))
            put(f'l{i}.{ff}.b1', w(f'{p}/{ff}/linear1/Add', 0))
            put(f'l{i}.{ff}.w2', w(f'{p}/{ff}/linear2/MatMul', 1))
            put(f'l{i}.{ff}.b2', w(f'{p}/{ff}/linear2/Add', 0))
        assert float(w(f'{p}/Mul', 1)) == 0.5 and float(w(f'{p}/Mul_1', 1)) == 0.5
        a = f'{p}/self_attn'
        q, k_, v = (w(f'{a}/linear_{x}/MatMul', 1) for x in 'qkv')
        put(f'l{i}.att.wqkv', np.concatenate([q, k_, v], axis=1))  # [1024, 3072]
        put(f'l{i}.att.bqkv', np.concatenate([w(f'{a}/linear_{x}/Add', 0) for x in 'qkv']))
        put(f'l{i}.att.wo', w(f'{a}/linear_out/MatMul', 1))
        put(f'l{i}.att.bo', w(f'{a}/linear_out/Add', 0))
        put(f'l{i}.att.wpos', w(f'{a}/linear_pos/MatMul', 1))
        put(f'l{i}.att.u', w(f'{a}/Add', 1))                     # pos_bias_u [8,128]
        put(f'l{i}.att.v', w(f'{a}/Add_1', 1))                   # pos_bias_v [8,128]
        d = float(w(f'{a}/Div', 1))
        att_div = d if att_div is None else att_div
        assert d == att_div
        c = f'{p}/conv'
        put(f'l{i}.conv.pw1.w', w(f'{c}/pointwise_conv1/Conv', 1)[:, :, 0].T)   # [1024, 2048]
        put(f'l{i}.conv.pw1.b', w(f'{c}/pointwise_conv1/Conv', 2))
        put(f'l{i}.conv.dw.w', w(f'{c}/depthwise_conv/Conv', 1)[:, 0, :])       # [1024, 9]
        put(f'l{i}.conv.dw.b', w(f'{c}/depthwise_conv/Conv', 2))
        put(f'l{i}.conv.pw2.w', w(f'{c}/pointwise_conv2/Conv', 1)[:, :, 0].T)   # [1024, 1024]
        put(f'l{i}.conv.pw2.b', w(f'{c}/pointwise_conv2/Conv', 2))
    # depthwise pad amounts (must be symmetric 4/4 for the kernel)
    pad_nodes = [n for n in enc.graph.node if n.name == '/layers.0/conv/depthwise_conv/Pad']
    del enc

    ctc = onnx.load(str(assets / 'ctc_decoder.onnx'))
    cn = node_inputs(ctc)
    ctc_w = cn['/decoder_layers/decoder_layers.0/Conv'][1][:, :, 0]    # [5633, 1024]
    ctc_b = cn['/decoder_layers/decoder_layers.0/Conv'][2]
    masks = json.loads((assets / 'language_masks.json').read_text())
    lang_cols = {}
    for lang in LANGS:
        m = masks[lang]
        cols = np.nonzero(np.asarray(m, dtype=bool))[0] if isinstance(m[0], bool) else np.asarray(m)
        assert len(cols) == 257, (lang, len(cols))
        lang_cols[lang] = cols
        put(f'ctc.{lang}.w', ctc_w[cols].T.copy())   # [1024, 257]
        put(f'ctc.{lang}.b', ctc_b[cols].copy())
        put(f'ctc.{lang}.cols', cols.astype(np.int32))

    dec = onnx.load(str(assets / 'rnnt_decoder.onnx'))
    dn = node_inputs(dec)
    put('rnnt.embed', dn['/embed/Gather'][0])                       # [5633, 640]
    for li, node in enumerate(['/dec_rnn/lstm/LSTM', '/dec_rnn/lstm/LSTM_1']):
        W, R, B = dn[node][1], dn[node][2], dn[node][3]
        put(f'rnnt.lstm{li}.W', W[0])    # [2560, 640] gates i,o,f,c (ONNX order)
        put(f'rnnt.lstm{li}.R', R[0])
        put(f'rnnt.lstm{li}.Wb', B[0, :2560].copy())
        put(f'rnnt.lstm{li}.Rb', B[0, 2560:].copy())
    for name, key in [('joint_enc', 'rnnt.joint_enc'), ('joint_pred', 'rnnt.joint_pred')]:
        m = onnx.load(str(assets / f'{name}.onnx'))
        mn = node_inputs(m)
        put(f'{key}.w', mn['/MatMul'][1])
        put(f'{key}.b', mn['/Add'][0])
    for lang in LANGS:
        m = onnx.load(str(assets / f'joint_post_net_{lang}.onnx'))
        mn = node_inputs(m)
        put(f'rnnt.post.{lang}.w', mn['/MatMul'][1])    # [640, 257]
        put(f'rnnt.post.{lang}.b', mn['/Add'][0])

    return tensors, xscale, att_div, pad_nodes


def main():
    assets, output = Path(sys.argv[1]), Path(sys.argv[2])
    tensors, xscale, att_div, pad_nodes = collect(assets)
    pos_rows = int(tensors['pos.table'].shape[0])
    meta = {'model_id': 'ai4bharat/indic-conformer-600m-multilingual',
            'revision': '2a77d305038dfc502fd9464e7d028b90381976cb', 'xscale': xscale,
            'att_div': att_div, 'layers': 24, 'd_model': 1024, 'heads': 8, 'head_dim': 128,
            'ff': 4096, 'conv_kernel': 9, 'pos_rows': pos_rows, 'langs': LANGS,
            'lstm_gate_order': 'iofc', 'blank_local': 256, 'sos_local': 256}
    header = {'meta': meta, 'tensors': {}}
    off = 0
    order = sorted(tensors)
    for name in order:
        a = tensors[name]
        off = (off + 255) // 256 * 256
        header['tensors'][name] = {'offset': off, 'shape': list(a.shape),
                                   'dtype': 'f32' if a.dtype == np.float32 else 'i32', 'nbytes': a.nbytes}
        off += a.nbytes
    hb = json.dumps(header, sort_keys=True).encode()
    base = (16 + len(hb) + 255) // 256 * 256
    h = hashlib.sha256()
    with output.open('wb') as f:
        f.write(b'VCIW0001' + np.uint64(len(hb)).tobytes())
        f.write(hb)
        f.write(b'\0' * (base - 16 - len(hb)))
        pos_now = 0
        for name in order:
            ent = header['tensors'][name]
            pad = ent['offset'] - pos_now
            f.write(b'\0' * pad)
            data = tensors[name].tobytes()
            f.write(data)
            h.update(name.encode()); h.update(data)
            pos_now = ent['offset'] + len(data)
    print(json.dumps({'tensors': len(order), 'bytes': output.stat().st_size, 'content_sha256': h.hexdigest(),
                      'xscale': xscale, 'att_div': att_div,
                      'dw_pad_node': [list(x.input) for x in pad_nodes]}))


if __name__ == '__main__':
    main()
