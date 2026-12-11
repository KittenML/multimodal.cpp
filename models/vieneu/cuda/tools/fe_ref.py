"""Vendor front end over a JSONL of {"text": ...}: the same JSON lines as fe_cli, for exact comparison (tool only).
  python fe_ref.py --code sources/vieneu/code --assets assets/vieneu texts.jsonl > ref.jsonl"""
import argparse, json, sys
ap = argparse.ArgumentParser(); ap.add_argument('--code', required=True); ap.add_argument('--assets', required=True)
ap.add_argument('texts'); a = ap.parse_args()
sys.path.insert(0, a.code + '/src'); sys.path.insert(0, a.code)
from transformers import PreTrainedTokenizerFast  # noqa: E402
from vieneu_utils.phonemize_text import normalize_to_chunks_v3_with_gaps, phonemize_text_with_emotions  # noqa: E402
from vieneu_utils.core_utils import max_expected_frames, gaps_to_silence  # noqa: E402
tok = PreTrainedTokenizerFast(tokenizer_file=a.assets + '/model/update/tokenizer.json')
for line in open(a.texts, encoding='utf-8'):
    t = json.loads(line)['text']
    chunks, gaps = normalize_to_chunks_v3_with_gaps(t, max_chars=256)
    pauses = gaps_to_silence(gaps)
    out = []
    for i, c in enumerate(chunks):
        ph = phonemize_text_with_emotions(c)
        ids = [16, 3] + tok.encode(ph, add_special_tokens=False) + [4]
        out.append({'text': c, 'phonemes': ph, 'ids': ids, 'cap': min(300, max_expected_frames(ph)),
                    'pause': round(pauses[i], 2) if i < len(pauses) else 0.5})
    print(json.dumps({'error': '', 'chunks': out}, ensure_ascii=False))
