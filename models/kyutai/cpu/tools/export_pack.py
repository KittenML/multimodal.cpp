"""Offline pack preparation for the Multimodal.cpp Kyutai TTS CPU plugin (never in the serving path).

Writes, next to the vendor checkpoint files the plugin memory-maps directly:
  kyutai_pack.json                 model constants (delays, token ids, sampling recipe, geometry)
  kyutai_aux.safetensors           Mimi codebook embeddings exactly as torch computes them
                                   (embedding_sum / cluster_usage.clamp(eps)), fp32
  voices/<name>.kvoice.safetensors per voice: condition sum [D] and the cross-attention K/V of every
                                   backbone layer [L, Tc, D], computed with the vendor's own fp32 math
                                   (F.linear on the fp32-upcast checkpoint weights), i.e. bit-identical to what
                                   the fp32 reference computes for every request.
Run in the vendor Python environment:
  python export_pack.py --assets assets/kyutai --out packs/kyutai
"""
import argparse
import hashlib
import json
import os
import sys
from pathlib import Path

import torch
from torch.nn import functional as F
from safetensors.torch import save_file


def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''):
            h.update(b)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--assets', required=True)
    ap.add_argument('--board', help=argparse.SUPPRESS)
    ap.add_argument('--out', required=True)
    ap.add_argument('--voice', action='append', default=[], help='extra voice safetensors (path relative to assets/voices)')
    a = ap.parse_args()
    os.environ['HF_HUB_OFFLINE'] = '1'
    if a.board:
        sys.path.insert(0, a.board)
        from adapters_native.kyutai_reference import Backend
        from adapters_native.assets import PINS
        tts, pin = Backend(a.assets, 'cpu', 'float32').tts, PINS['kyutai']
    else:
        from models.kyutai.tools.source import load
        tts, _, pin = load(Path(a.assets), 'cpu', 'float32')
    lm = tts.lm
    out = Path(a.out)
    (out / 'voices').mkdir(parents=True, exist_ok=True)
    root = Path(a.assets)

    voices = [pin['voice_file']] + a.voice
    vlist = []
    for vf in voices:
        cond = tts.make_condition_attributes([root / 'voices' / vf], cfg_coef=pin['cfg_coef'])
        with torch.no_grad():
            ct = lm.condition_provider.prepare_and_provide([cond])
            csum = lm.fuser.get_sum(ct).to(torch.float32).reshape(-1).contiguous()
            src = lm.fuser.get_cross(ct).to(torch.float32)  # [1, Tc, D]
            D = lm.dim
            ks, vs = [], []
            for layer in lm.transformer.layers:
                w = layer.cross_attention.in_projs[0].weight  # fp32 (bf16 values)
                kv = F.linear(src, w[D:])[0]
                ks.append(kv[:, :D].contiguous())
                vs.append(kv[:, D:].contiguous())
            K, V = torch.stack(ks).contiguous(), torch.stack(vs).contiguous()
        name = vf.replace('/', '__')
        p = out / 'voices' / (name + '.kvoice.safetensors')
        save_file({'cond_sum': csum, 'cross_k': K, 'cross_v': V, 'cross_src': src[0].contiguous()}, str(p),
                  metadata={'voice_file': vf, 'cfg_coef': str(pin['cfg_coef'])})
        vlist.append({'id': vf, 'alias': Path(vf).name.split('.wav')[0], 'file': 'voices/' + p.name, 'sha256': sha256(p),
                      'tc': int(K.shape[1])})
        print('voice', vf, K.shape)

    aux = {}
    q = tts.mimi.quantizer
    cbs = [l._codebook for l in q.rvq_first.vq.layers] + [l._codebook for l in q.rvq_rest.vq.layers]
    for i, cb in enumerate(cbs):
        aux[f'mimi.codebook.{i}'] = cb.embedding.detach().to(torch.float32).contiguous()
    aux['lm.initial_tokens'] = lm._get_initial_token().view(-1).to(torch.int64).contiguous()
    save_file(aux, str(out / 'kyutai_aux.safetensors'))

    tid = tts.machine.token_ids
    sched = list(lm.depformer_weights_per_step_schedule)
    pack = {
        'schema': 'multimodal.kyutai.pack.v1',
        'model': pin['model'], 'model_revision': pin['model_revision'], 'code_revision': pin['code_revision'],
        'files': {'lm': 'model/' + pin['model_file'], 'mimi': 'model/' + pin['mimi_file'],
                  'tokenizer': 'model/' + pin['tokenizer_file'], 'aux': 'kyutai_aux.safetensors'},
        'file_sha256': {'aux': sha256(out / 'kyutai_aux.safetensors')},
        'voices': vlist, 'default_voice': vlist[0]['alias'],
        'lm': {'dim': lm.dim, 'num_heads': lm.transformer.layers[0].self_attn.num_heads,
               'num_layers': len(lm.transformer.layers), 'context': 500,
               'ffn': int(lm.transformer.layers[0].gating.linear_out.weight.shape[1]),
               'text_card': lm.text_card, 'card': lm.card, 'n_q': lm.n_q, 'dep_q': lm.dep_q,
               'delays': list(lm.delays), 'audio_offset': lm.audio_offset,
               'zero_token_id': lm.zero_token_id, 'ungenerated_token_id': lm.ungenerated_token_id,
               'dep_dim': lm.depformer.layers[0].self_attn.embed_dim,
               'dep_heads': lm.depformer.layers[0].self_attn.num_heads, 'dep_layers': len(lm.depformer.layers),
               'dep_ffn': int(lm.depformer.layers[0].gating[0].linear_out.weight.shape[1]),
               'dep_schedule': sched, 'max_period': 10000},
        'tts': {'temp': tts.temp, 'top_k_text': 25, 'top_k_audio': 250, 'delay_steps': tts.delay_steps,
                'final_padding': tts.final_padding, 'max_gen_length': tts.max_gen_length,
                'padding_between': pin['padding_between'], 'initial_padding': tts.machine.initial_padding,
                'max_padding': tts.machine.max_padding, 'second_stream_ahead': tts.machine.second_stream_ahead,
                'multi_speaker': bool(tts.multi_speaker), 'frame_rate': float(tts.mimi.frame_rate),
                'token_ids': {'card': tid.card, 'new_word': tid.new_word, 'pad': tid.pad, 'main': tid.main,
                              'other': tid.other, 'zero': tid.zero, 'ungenerated': tid.ungenerated},
                'cfg_coef': pin['cfg_coef'], 'padding_bonus': pin['padding_bonus']},
        'mimi': {'sample_rate': tts.mimi.sample_rate, 'frame_size': tts.mimi.frame_size,
                 'n_q': tts.mimi.num_codebooks},
    }
    (out / 'kyutai_pack.json').write_text(json.dumps(pack, indent=1))
    print(json.dumps({k: v for k, v in pack.items() if k != 'voices'}, indent=1))


if __name__ == '__main__':
    main()
