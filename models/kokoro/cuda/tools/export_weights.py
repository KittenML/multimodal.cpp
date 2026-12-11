#!/usr/bin/env python3
"""Export hexgrad/Kokoro-82M (kokoro==0.9.4 KModel) to the kokoro-hip engine format.

Output: <out>.bin (raw little-endian fp32, 256-byte aligned tensors) and <out>.idx
(one line per tensor: "name ndim d0 .. dn-1 byte_offset").
Weight-norm parametrisations are resolved to effective weights (module.weight), so the
engine sees plain fp32 tensors equal to what PyTorch uses at inference.
Layouts (row-major):
  linear W        (Out, In)            -- PyTorch layout; engine computes X @ W^T
  conv1d taps     (K, Cout, Cin)       -- one (Cout, Cin) matrix per tap
  convT as GEMM   (K*Cout, Cin)        -- row k*Cout+co holds W_pt[:, co, k]
  LSTM            wih (2*4H, In) fwd|bwd, b (2*4H) = b_ih+b_hh, whhT_{f,b} (H, 4H)
Run on the device host only (never on the laptop).
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--assets', required=True)
    ap.add_argument('--out', required=True)
    a = ap.parse_args()
    from kokoro import KModel
    root = Path(a.assets)
    m = KModel(repo_id='hexgrad/Kokoro-82M', config=str(root / 'config.json'), model=str(root / 'kokoro-v1_0.pth')).eval()
    # Old-style weight_norm keeps `module.weight` as a cached tensor that is only recomputed by a forward pre-hook,
    # so after load_state_dict it still holds the random-init value. Fold g/v into a plain weight first.
    nwn = 0
    for mod in m.modules():
        if hasattr(mod, 'weight_g') and hasattr(mod, 'weight_v'):
            torch.nn.utils.remove_weight_norm(mod)
            nwn += 1
    print(f'folded weight_norm in {nwn} modules', file=sys.stderr)
    T = {}

    def put(name, t):
        t = t.detach().float().contiguous().cpu().numpy()
        assert name not in T, name
        T[name] = t

    def lin(name, mod, bias=True):
        put(name + '.w', mod.weight)
        if bias:
            put(name + '.b', mod.bias)

    def conv(name, mod, bias=True):
        w = mod.weight  # (Cout, Cin/groups, K)
        put(name + '.w', w.permute(2, 0, 1))
        if bias and mod.bias is not None:
            put(name + '.b', mod.bias)

    def convT(name, mod):
        w = mod.weight  # (Cin, Cout, K)
        cin, cout, k = w.shape
        put(name + '.w', w.permute(2, 1, 0).reshape(k * cout, cin))
        put(name + '.b', mod.bias)

    def lstm(name, mod):
        H = mod.hidden_size
        put(name + '.wih', torch.cat([mod.weight_ih_l0, mod.weight_ih_l0_reverse], 0))
        put(name + '.b', torch.cat([mod.bias_ih_l0 + mod.bias_hh_l0, mod.bias_ih_l0_reverse + mod.bias_hh_l0_reverse], 0))
        put(name + '.whhT_f', mod.weight_hh_l0.t())
        put(name + '.whhT_b', mod.weight_hh_l0_reverse.t())
        assert mod.weight_hh_l0.shape == (4 * H, H)

    def adain(name, mod):  # AdaIN1d: fc + InstanceNorm1d(affine)
        lin(name + '.fc', mod.fc)
        put(name + '.inw', mod.norm.weight)
        put(name + '.inb', mod.norm.bias)

    def resblk1d(name, blk):  # AdainResBlk1d
        adain(name + '.n1', blk.norm1)
        adain(name + '.n2', blk.norm2)
        conv(name + '.c1', blk.conv1)
        conv(name + '.c2', blk.conv2)
        if blk.learned_sc:
            put(name + '.sc.w', blk.conv1x1.weight[:, :, 0])
        if blk.upsample_type != 'none':
            put(name + '.pool.w', blk.pool.weight[:, 0, :])  # (C, 3)
            put(name + '.pool.b', blk.pool.bias)

    def adainres1(name, blk):  # AdaINResBlock1 (generator)
        for j in range(3):
            adain(f'{name}.{j}.n1', blk.adain1[j])
            adain(f'{name}.{j}.n2', blk.adain2[j])
            conv(f'{name}.{j}.c1', blk.convs1[j])
            conv(f'{name}.{j}.c2', blk.convs2[j])
            put(f'{name}.{j}.a1', blk.alpha1[j].reshape(-1))
            put(f'{name}.{j}.a2', blk.alpha2[j].reshape(-1))

    b = m.bert
    e = b.embeddings
    put('bert.wemb', e.word_embeddings.weight)
    put('bert.pemb', e.position_embeddings.weight)
    put('bert.temb', e.token_type_embeddings.weight[0])
    put('bert.eln.g', e.LayerNorm.weight)
    put('bert.eln.b', e.LayerNorm.bias)
    lin('bert.map', b.encoder.embedding_hidden_mapping_in)
    L = b.encoder.albert_layer_groups[0].albert_layers[0]
    at = L.attention
    put('bert.qkv.w', torch.cat([at.query.weight, at.key.weight, at.value.weight], 0))
    put('bert.qkv.b', torch.cat([at.query.bias, at.key.bias, at.value.bias], 0))
    lin('bert.o', at.dense)
    put('bert.aln.g', at.LayerNorm.weight)
    put('bert.aln.b', at.LayerNorm.bias)
    lin('bert.ffn', L.ffn)
    lin('bert.ffo', L.ffn_output)
    put('bert.fln.g', L.full_layer_layer_norm.weight)
    put('bert.fln.b', L.full_layer_layer_norm.bias)
    lin('benc', m.bert_encoder)

    p = m.predictor
    for i in range(3):
        lstm(f'pred.te.lstm{i}', p.text_encoder.lstms[2 * i])
        lin(f'pred.te.aln{i}.fc', p.text_encoder.lstms[2 * i + 1].fc)
    lstm('pred.lstm', p.lstm)
    lin('pred.dur', p.duration_proj.linear_layer)
    lstm('pred.shared', p.shared)
    for i in range(3):
        resblk1d(f'pred.F0.{i}', p.F0[i])
        resblk1d(f'pred.N.{i}', p.N[i])
    put('pred.F0proj.w', p.F0_proj.weight[:, :, 0])
    put('pred.F0proj.b', p.F0_proj.bias)
    put('pred.Nproj.w', p.N_proj.weight[:, :, 0])
    put('pred.Nproj.b', p.N_proj.bias)

    t = m.text_encoder
    put('te.emb', t.embedding.weight)
    for i in range(3):
        conv(f'te.cnn{i}', t.cnn[i][0])
        put(f'te.cnn{i}.ln.g', t.cnn[i][1].gamma)
        put(f'te.cnn{i}.ln.b', t.cnn[i][1].beta)
    lstm('te.lstm', t.lstm)

    d = m.decoder
    put('dec.F0conv.w', d.F0_conv.weight.reshape(-1))
    put('dec.F0conv.b', d.F0_conv.bias)
    put('dec.Nconv.w', d.N_conv.weight.reshape(-1))
    put('dec.Nconv.b', d.N_conv.bias)
    put('dec.asr.w', d.asr_res[0].weight[:, :, 0])
    put('dec.asr.b', d.asr_res[0].bias)
    resblk1d('dec.enc', d.encode)
    for i in range(4):
        resblk1d(f'dec.dec{i}', d.decode[i])
    g = d.generator
    put('gen.src.w', g.m_source.l_linear.weight.reshape(-1))
    put('gen.src.b', g.m_source.l_linear.bias)
    nc0 = g.noise_convs[0]
    assert nc0.kernel_size == (12,) and nc0.stride == (6,) and nc0.padding == (3,), (nc0.kernel_size, nc0.stride, nc0.padding)
    put('gen.nc0.w', nc0.weight.permute(0, 2, 1).reshape(nc0.weight.shape[0], -1))  # (256, 12*22) col = k*22+ci
    put('gen.nc0.b', nc0.bias)
    put('gen.nc1.w', g.noise_convs[1].weight[:, :, 0])
    put('gen.nc1.b', g.noise_convs[1].bias)
    adainres1('gen.nres0', g.noise_res[0])
    adainres1('gen.nres1', g.noise_res[1])
    convT('gen.ups0', g.ups[0])
    convT('gen.ups1', g.ups[1])
    for i in range(6):
        adainres1(f'gen.rb{i}', g.resblocks[i])
    conv('gen.post', g.conv_post)

    cfg = json.loads((root / 'config.json').read_text())
    meta = {'istftnet': cfg['istftnet'], 'n_token': cfg['n_token'], 'vocab': cfg['vocab']}
    out = Path(a.out)
    off = 0
    lines = []
    with open(str(out) + '.bin', 'wb') as f:
        for name, arr in T.items():
            pad = (-off) % 256
            f.write(b'\0' * pad)
            off += pad
            lines.append(f"{name} {arr.ndim} {' '.join(str(x) for x in arr.shape)} {off}")
            data = arr.astype('<f4').tobytes()
            f.write(data)
            off += len(data)
    Path(str(out) + '.idx').write_text('\n'.join(lines) + '\n')
    Path(str(out) + '.meta.json').write_text(json.dumps(meta))
    print(f'exported {len(T)} tensors, {off/1e6:.1f} MB', file=sys.stderr)


if __name__ == '__main__':
    main()
