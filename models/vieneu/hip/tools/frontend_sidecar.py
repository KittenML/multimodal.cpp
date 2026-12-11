"""VieNeu front-end sidecar for the vieneu-hip plugin (interim, until the native front end lands).

Out-of-process helper speaking the helper transport: frames of a 4-byte little-endian length + UTF-8 JSON
on stdin/stdout. Request {"id": n, "lang": "vi", "text": "...", "max_frames": 300}; response
{"id": n, "chunks": [{"ids": [...], "phonemes": "...", "cap": int, "pause_s": float, "pause_samples": int}],
 "error": null}. It runs the vendor's own code only: text chunking + normaliser + SEA-G2P
(vieneu_utils.phonemize_text), the model tokenizer, the prompt token layout of build_prompt_2d
([style, text_prompt_start] + phoneme ids + [text_prompt_end]) and the frame cap max_expected_frames. No model
weights are loaded. The plugin appends the voice's reference rows and runs everything else in C++/HIP.

  python -I frontend_sidecar.py --source work/vn/code --model-dir work/vn/assets/model/<subfolder>
"""
import argparse, json, os, struct, sys


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--source', default='work/vn/code')
    ap.add_argument('--model-dir', required=True)
    ap.add_argument('--style', type=int, default=16)
    ap.add_argument('--max-chars', type=int, default=256)
    a = ap.parse_args()
    os.environ.setdefault('HF_HUB_OFFLINE', '1')
    os.environ.setdefault('TRANSFORMERS_OFFLINE', '1')
    sys.path.insert(0, os.path.join(a.source, 'src'))
    sys.path.insert(0, a.source)
    from transformers import AutoTokenizer
    from vieneu_utils import phonemize_text as PT
    from vieneu_utils.core_utils import max_expected_frames, gaps_to_silence
    tok = AutoTokenizer.from_pretrained(a.model_dir)
    cfg = json.load(open(os.path.join(a.model_dir, 'config.json')))
    tps = int(cfg.get('text_prompt_start_token_id', 3))
    tpe = int(cfg.get('text_prompt_end_token_id', 4))
    chunker = getattr(PT, 'normalize_to_chunks_v3_with_gaps', None)

    def chunks_of(text, max_frames):
        if chunker is not None:
            parts = chunker(text, max_chars=a.max_chars)
            # [(chunk_text_or_phonemes, gap_kind)] or ([chunks], [gaps]) depending on the vendor revision
            if isinstance(parts, tuple) and len(parts) == 2 and isinstance(parts[0], list):
                pairs = list(zip(parts[0], parts[1] + [''] * (len(parts[0]) - len(parts[1]))))
            else:
                pairs = [(p[0], p[1]) if isinstance(p, (tuple, list)) else (p, '') for p in parts]
        else:
            pairs = [(text, '')]
        out = []
        for i, (ct, gap) in enumerate(pairs):
            ph = PT.phonemize_text_with_emotions(ct)
            ids = [a.style, tps] + tok.encode(ph, add_special_tokens=False) + [tpe]
            pause = float(gaps_to_silence([gap])[0]) if (gap and i < len(pairs) - 1) else 0.0
            out.append({'ids': ids, 'phonemes': ph, 'cap': int(min(max_frames, max_expected_frames(ph))),
                        'pause_s': pause, 'pause_samples': int(round(pause * 48000))})
        return out

    rin, wout = sys.stdin.buffer, sys.stdout.buffer
    while True:
        hdr = rin.read(4)
        if len(hdr) < 4:
            return
        (n,) = struct.unpack('<I', hdr)
        req = json.loads(rin.read(n).decode('utf-8'))
        try:
            resp = {'id': req.get('id'), 'chunks': chunks_of(req['text'], int(req.get('max_frames', 300))), 'error': None}
        except Exception as e:  # noqa: BLE001
            resp = {'id': req.get('id'), 'chunks': [], 'error': f'{type(e).__name__}: {e}'}
        b = json.dumps(resp, ensure_ascii=False).encode('utf-8')
        wout.write(struct.pack('<I', len(b)) + b)
        wout.flush()


if __name__ == '__main__':
    main()
