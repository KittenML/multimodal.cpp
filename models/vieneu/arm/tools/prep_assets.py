#!/usr/bin/env python3
"""Prepare phone inputs on the x86 build host with the VENDOR code (vendor venv), identical for both arms.

Writes to OUT/:
  fixtures/fixtures.txt            "<id> <T> <maxf> <seed>" per fixture (one text chunk each, asserted)
  fixtures/prompt_<id>.f32         vendor _build_rows + _embed_rows (incl. speaker anchor), [T][768] fp32
  fixtures/anchor.f32              vendor _speaker_anchor(Hai Dang speaker_emb), [768]
  fixtures/meta.json               texts, phonemes, crc, frame caps
  assets/heads_text.f32            vieneu_v3_heads.npz text_emb  [419][768] fp32 (vendor numpy heads)
  assets/heads_audio.f32           vieneu_v3_heads.npz audio_emb [16][1024][768] fp32
  assets/codec_spec.txt            codec_browser_onnx_meta.json streaming_decode state spec, flattened
Run: sources/vieneu/venv/bin/python -I prep_assets.py --assets assets/vieneu \
       --source sources/vieneu/code --fixtures work/vp/board/fixtures/load-vi.jsonl --n 12 --out work/vp/phone
"""
import argparse, json, sys, zlib
from pathlib import Path

import numpy as np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--assets', required=True)
    ap.add_argument('--source', required=True)
    ap.add_argument('--fixtures', required=True)
    ap.add_argument('--start', type=int, default=0)
    ap.add_argument('--n', type=int, default=12)
    ap.add_argument('--out', required=True)
    a = ap.parse_args()
    src = Path(a.source)
    sys.path.insert(0, str(src / 'src'))
    sys.path.insert(0, str(src))
    from vieneu._v3_turbo_engine.onnx_runtime_lite import OnnxV3LiteEngine
    from vieneu_utils.phonemize_text import phonemize_text_with_emotions, normalize_to_chunks_v3_with_gaps
    from vieneu_utils.core_utils import max_expected_frames, strip_encoder_pad_frame
    from tokenizers import Tokenizer

    root = Path(a.assets)
    vd, cd = root / 'model' / 'onnx_update', root / 'codec'
    out = Path(a.out)
    (out / 'fixtures').mkdir(parents=True, exist_ok=True)
    (out / 'assets').mkdir(parents=True, exist_ok=True)
    lite = OnnxV3LiteEngine.__new__(OnnxV3LiteEngine)  # vendor numpy helpers, no ORT sessions
    c = json.loads((vd / 'config.json').read_text(encoding='utf-8'))
    lite.cfg = c; lite.n_vq = int(c['n_vq']); lite.hidden = int(c['hidden_size'])
    lite.audio_pad = int(c['audio_pad_token_id']); lite.tps = int(c['text_prompt_start_token_id'])
    lite.tpe = int(c['text_prompt_end_token_id']); lite.sgs = int(c['speech_generation_start_token_id'])
    lite.ref_slot = int(c['audio_ref_slot_token_id']); lite.default_style_id = int(c.get('default_style_token_id', 16))
    lite.use_speaker_embedding = bool(c.get('use_speaker_embedding', False))
    assert lite.sgs == 5 and int(c['speech_generation_end_token_id']) == 6 and lite.n_vq == 16, c
    z = np.load(vd / 'vieneu_v3_heads.npz')
    lite.text_emb = z['text_emb'].astype(np.float32); lite.audio_emb = z['audio_emb'].astype(np.float32)
    lite.xvec_w = z['xvec_w'].astype(np.float32); lite.xvec_b = z['xvec_b'].astype(np.float32)
    lite.xvec_ln_w = z['xvec_ln_w'].astype(np.float32); lite.xvec_ln_b = z['xvec_ln_b'].astype(np.float32)
    lite.xvec_ln_eps = float(z['xvec_ln_eps'])
    lite.tokenizer = Tokenizer.from_file(str(vd / 'tokenizer.json'))
    style_id = lite._resolve_style_id()
    voices = json.loads((src / 'src/vieneu/assets/voices_v3_turbo.json').read_text(encoding='utf-8'))
    v = voices['presets']['Hải Đăng']
    spk = np.asarray(v['speaker_emb'], np.float32)
    ref = strip_encoder_pad_frame(np.asarray(v['codes'], np.int64))
    anchor = lite._speaker_anchor(spk)
    np.ascontiguousarray(anchor, np.float32).tofile(out / 'fixtures' / 'anchor.f32')

    texts = [json.loads(l) for l in open(a.fixtures, encoding='utf-8')][a.start:a.start + a.n]
    meta = []
    with open(out / 'fixtures' / 'fixtures.txt', 'w') as f:
        for i, fx in enumerate(texts):
            chunks, gaps = normalize_to_chunks_v3_with_gaps(fx['text'], max_chars=256)
            assert len(chunks) == 1, (fx['id'], chunks)
            ph = phonemize_text_with_emotions(chunks[0])
            maxf = min(300, max_expected_frames(ph))
            rows = lite._build_rows(ph, ref, style_id)
            emb = np.ascontiguousarray(lite._embed_rows(rows, anchor)[0], np.float32)
            fid = '%02d' % i
            emb.tofile(out / 'fixtures' / f'prompt_{fid}.f32')
            seed = (zlib.crc32(chunks[0].encode()) << 8) | 0
            f.write(f'{fid} {emb.shape[0]} {maxf} {seed}\n')
            meta.append(dict(fid=fid, id=fx['id'], text=fx['text'], chunk=chunks[0], phonemes=ph, T=int(emb.shape[0]),
                             maxf=int(maxf), seed=int(seed), ph_crc='%08x' % zlib.crc32(ph.encode())))
    (out / 'fixtures' / 'meta.json').write_text(json.dumps(meta, ensure_ascii=False, indent=1))
    np.ascontiguousarray(lite.text_emb).tofile(out / 'assets' / 'heads_text.f32')
    np.ascontiguousarray(lite.audio_emb).tofile(out / 'assets' / 'heads_audio.f32')
    m = json.loads((cd / 'codec_browser_onnx_meta.json').read_text(encoding='utf-8'))['streaming_decode']
    lines = []
    for t in m['transformer_offsets']:
        lines.append(f"{t['input_name']} {t['output_name']} i32 0 " + ' '.join(map(str, t['shape'])))
    for x in m['attention_caches']:
        lines.append(f"{x['offset_input_name']} {x['offset_output_name']} i32 0 " + ' '.join(map(str, x['offset_shape'])))
        lines.append(f"{x['cached_keys_input_name']} {x['cached_keys_output_name']} f32 0 " + ' '.join(map(str, x['cache_shape'])))
        lines.append(f"{x['cached_values_input_name']} {x['cached_values_output_name']} f32 0 " + ' '.join(map(str, x['cache_shape'])))
        lines.append(f"{x['cached_positions_input_name']} {x['cached_positions_output_name']} i32 -1 " + ' '.join(map(str, x['positions_shape'])))
    (out / 'assets' / 'codec_spec.txt').write_text('\n'.join(lines) + '\n')
    print(json.dumps(dict(n=len(meta), T=[m_['T'] for m_ in meta], maxf=[m_['maxf'] for m_ in meta],
                          anchor_norm=float(np.linalg.norm(anchor)), spec_lines=len(lines))))


if __name__ == '__main__':
    main()
