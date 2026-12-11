"""Build the vieneu CUDA weight pack (`vieneu-cuda.vnpk`) from the vendor checkpoint, through the vendor's own
modules, so every stored value is the one the vendor computes with (weight-norm folded by the module itself,
RLFQ code tables computed by `quantizer.decode_code`, voice x-vector and reference-row embeddings computed by
`model.xvec_proj` / `model._build_inputs_embeds`).

Tool only (not in the serving path). Run in the vendor venv on a GPU host:
  python convert_pack.py --code path/to/code --assets assets/vieneu --out path/to/pack

Pack layout: one file `<out>.bin` = 16-byte magic+header length, a UTF-8 JSON header, then tensors (256-byte
aligned, little endian). Header: {"config": {...}, "tensors": {name: {"dtype","shape","offset","nbytes"}},
"voices": [...], "tokenizer": {...}, "codec": {...}}. A sha256 of the whole file goes to `<out>.sha256`.
"""
import argparse, hashlib, json, os, struct, sys

import numpy as np
import torch

ap = argparse.ArgumentParser()
ap.add_argument('--code', required=True)
ap.add_argument('--assets', required=True)
ap.add_argument('--out', required=True)
a = ap.parse_args()
os.environ.setdefault('NVIDIA_TF32_OVERRIDE', '0')
os.environ.update(HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1')
sys.path.insert(0, a.code + '/src'); sys.path.insert(0, a.code)
from vieneu import Vieneu  # noqa: E402

tts = Vieneu(mode='v3turbo', backend='pytorch', device='cuda', precision='fp32', max_streams=1,
             backbone_repo=a.assets + '/model', model_subfolder='update', moss_tokenizer=a.assets + '/codec',
             dtype='bfloat16', threads=2)
be = tts._get_batch_engine()
model = be.model
cfg = model.config
tok = be.tts.audio_tokenizer if hasattr(be.tts, 'audio_tokenizer') else tts.engine.audio_tokenizer
assert len(model.acoustic_decoder.layers) == cfg.local_num_hidden_layers

tensors = {}


def put(name, t, dtype):
    t = t.detach()
    if dtype == 'bf16':
        t = t.to(torch.bfloat16).contiguous().cpu()
        raw = t.view(torch.int16).numpy().tobytes()
    elif dtype == 'f32':
        raw = t.to(torch.float32).contiguous().cpu().numpy().tobytes()
    elif dtype == 'i32':
        raw = t.to(torch.int32).contiguous().cpu().numpy().tobytes()
    else:
        raise ValueError(dtype)
    tensors[name] = (dtype, list(t.shape), raw)


def il(gate, up, g):
    """Interleave gate/up rows in groups of g: [gate[0:g], up[0:g], gate[g:2g], up[g:2g], ...]."""
    n, k = gate.shape
    return torch.stack([gate.view(n // g, g, k), up.view(n // g, g, k)], 1).reshape(2 * n, k)


GU = 16  # SwiGLU interleave group: one GEMM block of 32 columns = 16 gate + 16 up (kernels/gpu/vieneu/vn_gemm.cuh)
with torch.no_grad():
    put('emb.text', model.text_embeddings.weight, 'bf16')
    put('emb.audio', torch.stack([e.weight for e in model.audio_embeddings]), 'bf16')
    th = torch.zeros(448, cfg.hidden_size, dtype=torch.bfloat16, device=model.text_embeddings.weight.device)
    th[:cfg.text_vocab_size] = model.text_lm_head.weight
    put('head.text', th, 'bf16')
    for h, e in zip(model.audio_lm_heads, model.audio_embeddings):
        assert h.weight.data_ptr() == e.weight.data_ptr(), 'audio heads are expected to be tied to the embeddings'
    bb = model.semantic_backbone
    for l, layer in enumerate(bb.layers):
        at, mlp = layer.self_attn, layer.mlp
        put(f'bb.{l}.qkv', torch.cat([at.q_proj.weight, at.k_proj.weight, at.v_proj.weight]), 'bf16')
        put(f'bb.{l}.o', at.o_proj.weight, 'bf16')
        put(f'bb.{l}.gu', il(mlp.gate_proj.weight, mlp.up_proj.weight, GU), 'bf16')
        put(f'bb.{l}.down', mlp.down_proj.weight, 'bf16')
        put(f'bb.{l}.n1', layer.input_layernorm.weight, 'bf16')
        put(f'bb.{l}.n2', layer.post_attention_layernorm.weight, 'bf16')
        put(f'bb.{l}.qn', at.q_norm.weight, 'bf16')
        put(f'bb.{l}.kn', at.k_norm.weight, 'bf16')
        assert at.q_proj.bias is None and at.o_proj.bias is None
    put('bb.norm', bb.norm.weight, 'bf16')
    dec = model.acoustic_decoder
    put('loc.pos', dec.slot_pos_emb.weight, 'bf16')
    for l, layer in enumerate(dec.layers):
        put(f'loc.{l}.qkv', layer.attn.qkv.weight, 'bf16')
        put(f'loc.{l}.o', layer.attn.o_proj.weight, 'bf16')
        put(f'loc.{l}.gu', il(layer.ff_gate.weight, layer.ff_up.weight, GU), 'bf16')
        put(f'loc.{l}.down', layer.ff_down.weight, 'bf16')
        put(f'loc.{l}.n1', layer.norm1.weight, 'bf16')
        put(f'loc.{l}.n2', layer.norm2.weight, 'bf16')
        put(f'loc.{l}.qn', layer.attn.q_norm.weight, 'bf16')
        put(f'loc.{l}.kn', layer.attn.k_norm.weight, 'bf16')
    put('loc.norm', dec.norm.weight, 'bf16')

    # ---- voices: x-vector projection and reference-row embeddings, computed by the vendor modules
    voices = []
    dev = model.text_embeddings.weight.device
    for name, v in tts._preset_voices.items():
        spk = be.tts._resolve_speaker_emb(v['speaker_emb'])          # (1, 192) fp32
        codes = v.get('codes')
        xvec = model.xvec_proj(spk.to(torch.bfloat16))[0] if model.xvec_proj is not None else None
        ent = {'name': name, 'aliases': v.get('aliases', []), 'gender': v.get('gender', ''),
               'description': v.get('description', '')}
        if xvec is not None:
            put(f'voice.{len(voices)}.xvec', xvec, 'bf16')
        if codes is not None:
            c = torch.as_tensor(np.asarray(codes), dtype=torch.long, device=dev)  # (T, 16)
            rows = torch.full((c.shape[0], cfg.n_vq + 1), cfg.audio_pad_token_id, dtype=torch.long, device=dev)
            rows[:, 0] = cfg.audio_ref_slot_token_id
            rows[:, 1:] = c
            emb = model._build_inputs_embeds(rows.unsqueeze(0), speaker_emb=spk)[0]   # (T, H) bf16, xvec added
            put(f'voice.{len(voices)}.ref', emb, 'bf16')
            ent['ref_frames'] = int(c.shape[0])
        voices.append(ent)
    default_voice = tts._default_voice

    # ---- codec (fp32): RLFQ tables, output projection, decoder stages
    q = tok.quantizer
    nq = len(q.quantizers)
    codes_all = torch.arange(1024, device=dev).view(1, 1024)
    tables = torch.stack([q.quantizers[i].decode_code(codes_all)[0].transpose(0, 1) for i in range(nq)])  # (16,1024,512)
    put('codec.rlfq.table', tables, 'f32')
    ow = q.output_proj.weight
    put('codec.rlfq.out_w', ow.reshape(ow.shape[0], ow.shape[1]), 'f32')
    put('codec.rlfq.out_b', q.output_proj.bias, 'f32')
    plan = []
    rate = 1
    si = 0
    for m in tok.decoder:
        tn = type(m).__name__
        if tn.endswith('PatchedPretransform'):
            plan.append({'kind': 'patch', 'size': int(m.patch_size)})
            rate *= int(m.patch_size)
            continue
        tr = m.transformer
        a0 = tr.layers[0].self_attn
        st = {'kind': 'stage', 'index': si, 'tpf': rate, 'layers': len(tr.layers), 'd_model': int(a0.embed_dim),
              'heads': int(a0.num_heads), 'context': int(a0.context), 'in_dim': int(m.input_proj.weight.shape[1]),
              'out_dim': int(m.output_proj.weight.shape[0]),
              'max_period': float(tr.rope.max_period) if tr.rope is not None else 0.0}
        put(f'codec.s{si}.in', m.input_proj.weight, 'f32')
        put(f'codec.s{si}.out', m.output_proj.weight, 'f32')
        for l, layer in enumerate(tr.layers):
            at = layer.self_attn
            assert type(layer.norm1).__name__ == 'LayerNorm'
            put(f'codec.s{si}.{l}.n1w', layer.norm1.weight, 'f32'); put(f'codec.s{si}.{l}.n1b', layer.norm1.bias, 'f32')
            put(f'codec.s{si}.{l}.n2w', layer.norm2.weight, 'f32'); put(f'codec.s{si}.{l}.n2b', layer.norm2.bias, 'f32')
            put(f'codec.s{si}.{l}.qkv', at.in_proj.weight, 'f32')
            put(f'codec.s{si}.{l}.o', at.out_proj.weight, 'f32')
            put(f'codec.s{si}.{l}.ls1', layer.layer_scale_1.scale, 'f32')
            put(f'codec.s{si}.{l}.ls2', layer.layer_scale_2.scale, 'f32')
            put(f'codec.s{si}.{l}.ff1', layer.ffn[0].weight, 'f32')
            put(f'codec.s{si}.{l}.ff2', layer.ffn[2].weight, 'f32')
            assert layer.ffn[0].bias is None and type(layer.ffn[1]).__name__ == 'GELU' and layer.ffn[1].approximate == 'none'
        plan.append(st)
        si += 1
    channels = int(tok.number_channels) if getattr(tok, 'enable_channel_interleave', True) else 1

    # ---- tokenizer (byte-level BPE): vocab + merges + specials, for the native frontend
    tj = json.load(open(a.assets + '/model/update/tokenizer.json', encoding='utf-8'))

header = {
    'format': 'vieneu-cuda-pack-1',
    'config': {k: getattr(cfg, k) for k in ['hidden_size', 'num_hidden_layers', 'num_attention_heads', 'num_key_value_heads',
                                            'head_dim', 'intermediate_size', 'rope_theta', 'rms_norm_eps', 'text_vocab_size',
                                            'audio_vocab_size', 'n_vq', 'local_num_hidden_layers', 'local_num_attention_heads',
                                            'local_intermediate_size', 'max_position_embeddings', 'audio_pad_token_id',
                                            'speech_generation_start_token_id', 'speech_generation_end_token_id',
                                            'text_prompt_start_token_id', 'text_prompt_end_token_id', 'audio_ref_slot_token_id',
                                            'default_style_token_id', 'use_speaker_embedding']},
    'gu_group': GU,
    'voices': voices, 'default_voice': default_voice,
    'codec': {'plan': plan, 'channels': channels, 'num_quantizers': nq, 'samples_per_frame': rate // channels,
              'sample_rate': int(tok.sampling_rate) if hasattr(tok, 'sampling_rate') else 48000},
    'tokenizer': {'vocab': tj['model']['vocab'], 'merges': tj['model']['merges'],
                  'added': [(t['id'], t['content']) for t in tj['added_tokens']],
                  'pre_tokenizer_regex': tj['pre_tokenizer']['pretokenizers'][0]['pattern']['Regex']},
    'source': {'model_revision': '61b85e3d937fbbacb387714180e8182823512523',
               'codec_revision': '6aa02b01e445cc585582cf0ba480bc3ea6c8dd68', 'code_revision': '22dd2ef'},
    'tensors': {},
}
off = 0
for name, (dt, shape, raw) in tensors.items():
    off = (off + 255) // 256 * 256
    header['tensors'][name] = {'dtype': dt, 'shape': shape, 'offset': off, 'nbytes': len(raw)}
    off += len(raw)
hj = json.dumps(header, ensure_ascii=False).encode('utf-8')
base = (16 + len(hj) + 255) // 256 * 256
os.makedirs(os.path.dirname(a.out) or '.', exist_ok=True)
h = hashlib.sha256()
with open(a.out + '.bin', 'wb') as f:
    pre = b'VNPK' + struct.pack('<IQ', 1, len(hj))
    f.write(pre); f.write(hj); f.write(b'\0' * (base - 16 - len(hj)))
    pos = 0
    for name, (dt, shape, raw) in tensors.items():
        o = header['tensors'][name]['offset']
        f.write(b'\0' * (o - pos)); f.write(raw); pos = o + len(raw)
with open(a.out + '.bin', 'rb') as f:
    for blk in iter(lambda: f.read(1 << 20), b''):
        h.update(blk)
open(a.out + '.sha256', 'w').write(h.hexdigest() + '\n')
print(json.dumps({'tensors': len(tensors), 'bytes': base + off, 'sha256': h.hexdigest(), 'voices': len(voices),
                  'default_voice': default_voice, 'codec_plan': [p['kind'] for p in plan]}, ensure_ascii=False))
