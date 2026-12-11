#!/usr/bin/env python3
"""Build the VieNeu CPU weight pack (.vcpk) from the vendor CPU reference export (onnx_update).

Sources (vendor fp32 ONNX export, model revision 61b85e3d, onnx_update/):
  vieneu_decode_step.onnx (+ vieneu_backbone_shared.data)  -> backbone (fp32 initialisers, checked bf16-exact)
  vieneu_acoustic_cached.onnx                                -> acoustic decoder (int8 MatMulInteger weights + scales)
  vieneu_v3_heads.npz                                        -> tied text/audio embeddings = heads (checked bf16-exact)
Every fp32 tensor stored as bf16 is asserted to be exactly representable (low 16 bits zero), so the pack is a
lossless re-encoding of the reference weights.
"""
import argparse, struct, sys
import numpy as np
import onnx
from onnx import numpy_helper

H, L, FF = 768, 12, 3072


def bf16_exact(a, name):
    a = np.ascontiguousarray(a, dtype=np.float32)
    u = a.view(np.uint32)
    if np.any(u & 0xFFFF):
        raise SystemExit(f'{name}: not bf16-exact; refusing lossy conversion')
    return (u >> 16).astype(np.uint16)


def panels_bf16(W, name):
    """W (K, N) fp32 -> bf16 panels [ceil(N/16)][K][16] (zero padded)."""
    K, N = W.shape
    P = (N + 15) // 16
    Wp = np.zeros((K, P * 16), np.float32)
    Wp[:, :N] = W
    b = bf16_exact(Wp, name).reshape(K, P, 16).transpose(1, 0, 2)
    return np.ascontiguousarray(b)


def panels_i8(W):
    """W (K, N) int8 -> [N/16][K/2][2 groups][8 cols][2 k] int8."""
    K, N = W.shape
    assert K % 2 == 0 and N % 16 == 0
    w = W.reshape(K // 2, 2, N // 16, 2, 8)          # kp, kk, panel, group, col
    w = w.transpose(2, 0, 3, 4, 1)                    # panel, kp, group, col, kk
    return np.ascontiguousarray(w).astype(np.int8).reshape(N // 16, K * 16)


def const_value(graph, out_name):
    for n in graph.node:
        if n.op_type == 'Constant' and n.output[0] == out_name:
            return numpy_helper.to_array(n.attribute[0].t)
    raise KeyError(out_name)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--onnx-dir', required=True)
    p.add_argument('--out', required=True)
    a = p.parse_args()
    d = a.onnx_dir.rstrip('/') + '/'
    T = {}

    # ---- backbone ----
    m = onnx.load(d + 'vieneu_decode_step.onnx', load_external_data=True)
    g = m.graph
    init = {t.name: t for t in g.initializer}
    mats = []
    for n in g.node:
        if n.op_type == 'MatMul' and len(n.input) == 2 and n.input[1] in init:
            mats.append(numpy_helper.to_array(init[n.input[1]]))
    assert len(mats) == 7 * L, len(mats)
    shapes = [(H, 768), (H, 256), (H, 256), (768, H), (H, FF), (H, FF), (FF, H)]
    for i in range(L):
        q, k, v, o, gt, up, dn = mats[7 * i:7 * i + 7]
        for x, s in zip((q, k, v, o, gt, up, dn), shapes):
            assert x.shape == s, (i, x.shape, s)
        pre = f'bb.{i}.'
        T[pre + 'qkv'] = panels_bf16(np.concatenate([q, k, v], 1), pre + 'qkv')
        T[pre + 'o'] = panels_bf16(o, pre + 'o')
        T[pre + 'gu'] = panels_bf16(np.concatenate([gt, up], 1), pre + 'gu')
        T[pre + 'down'] = panels_bf16(dn, pre + 'down')
        def nw(name):
            return numpy_helper.to_array(init[name]).astype(np.float32)
        T[pre + 'ln1'] = nw(f'c.layers.{i}.input_layernorm.weight')
        T[pre + 'ln2'] = nw(f'c.layers.{i}.post_attention_layernorm.weight')
        T[pre + 'qn'] = nw(f'c.layers.{i}.self_attn.q_norm.weight')
        T[pre + 'kn'] = nw(f'c.layers.{i}.self_attn.k_norm.weight')
    T['bb.norm'] = numpy_helper.to_array(init['c.norm.weight']).astype(np.float32)
    inv = const_value(g, '/Constant_1_output_0').astype(np.float32).reshape(-1)
    assert inv.shape == (32,), inv.shape
    T['bb.inv_freq'] = inv

    # ---- acoustic ----
    m = onnx.load(d + 'vieneu_acoustic_cached.onnx')
    g = m.graph
    init = {t.name: numpy_helper.to_array(t) for t in g.initializer}
    def q(name):
        w, s, z = init[name + '_quantized'], init[name + '_scale'], init[name + '_zero_point']
        assert w.dtype == np.int8 and not np.any(z), name
        return w, s.astype(np.float32)
    wq, sq = q('onnx::MatMul_190'); assert wq.shape == (H, 2304)
    wo, so = q('onnx::MatMul_194'); assert wo.shape == (H, H)
    wg, sg = q('onnx::MatMul_195'); wu, su = q('onnx::MatMul_196'); assert wg.shape == (H, 2048)
    wd, sd = q('onnx::MatMul_197'); assert wd.shape == (2048, H)
    T['ac.qkv'] = panels_i8(wq); T['ac.qkv.s'] = sq
    T['ac.o'] = panels_i8(wo); T['ac.o.s'] = so
    T['ac.gu'] = panels_i8(np.concatenate([wg, wu], 1)); T['ac.gu.s'] = np.concatenate([sg, su])
    T['ac.down'] = panels_i8(wd); T['ac.down.s'] = sd
    T['ac.ln1'] = init['c.layers.0.norm1.weight'].astype(np.float32)
    T['ac.ln2'] = init['c.layers.0.norm2.weight'].astype(np.float32)
    T['ac.qn'] = init['c.layers.0.attn.q_norm.weight'].astype(np.float32)
    T['ac.kn'] = init['c.layers.0.attn.k_norm.weight'].astype(np.float32)
    T['ac.lnf'] = init['c.final_norm.weight'].astype(np.float32)
    pos = const_value(g, '/c/Constant_4_output_0').astype(np.float32)
    assert pos.shape == (17, H)
    T['ac.pos'] = pos

    # ---- heads / embeddings ----
    z = np.load(d + 'vieneu_v3_heads.npz')
    te = z['text_emb'].astype(np.float32); ae = z['audio_emb'].astype(np.float32)
    assert te.shape == (419, H) and ae.shape == (16, 1024, H), (te.shape, ae.shape)
    T['hd.text'] = panels_bf16(te.T, 'hd.text')                                   # K=768, N=419 -> 432
    T['hd.audio'] = np.ascontiguousarray(np.stack([panels_bf16(ae[c].T, f'hd.audio.{c}') for c in range(16)]))
    T['emb.text'] = bf16_exact(te, 'emb.text').reshape(419, H)
    T['emb.audio'] = bf16_exact(ae, 'emb.audio').reshape(16, 1024, H)

    # ---- write ----
    names = list(T)
    hdr = 16 + len(names) * (64 + 4 + 4 + 32 + 8 + 8)
    off = (hdr + 63) // 64 * 64
    entries, blobs = [], []
    for nme in names:
        arr = np.ascontiguousarray(T[nme])
        dt = {np.dtype(np.float32): 0, np.dtype(np.uint16): 1, np.dtype(np.int8): 2}[arr.dtype]
        shp = list(arr.shape) + [0] * (4 - arr.ndim)
        entries.append(struct.pack('<64sII4QQQ', nme.encode(), dt, arr.ndim, *shp, off, arr.nbytes))
        blobs.append((off, arr.tobytes()))
        off = (off + arr.nbytes + 63) // 64 * 64
    with open(a.out, 'wb') as f:
        f.write(b'VCPKv001' + struct.pack('<Q', len(names)))
        for e in entries:
            f.write(e)
        for o, b in blobs:
            f.seek(o)
            f.write(b)
    print(f'wrote {a.out}: {len(names)} tensors, {off / 1e6:.1f} MB')


if __name__ == '__main__':
    main()
