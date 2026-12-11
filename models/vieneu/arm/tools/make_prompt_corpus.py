#!/usr/bin/env python3
"""Reference corpus for the C++ prompt port (lane vieneu-phone tool; build host, vendor venv).

For every text of the given fixture files: the vendor frontend chunks (normalize_to_chunks_v3_with_gaps,
max_chars 256) and per chunk the vendor phonemes (phonemize_text_with_emotions), the HF tokenizer ids
(tokenizer.encode(ph, add_special_tokens=False)), max_expected_frames, syllable_count and whether the phoneme string
is NFC. One JSON line per chunk: {"text","chunk","ph","ids","maxf","syl","nfc"}.
Run: sources/vieneu/venv/bin/python -I make_prompt_corpus.py --source sources/vieneu/code \
       --tokenizer assets/vieneu/model/onnx_update/tokenizer.json --out corpus.jsonl FIXTURES.jsonl...
"""
import argparse, json, sys, unicodedata
from pathlib import Path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--source', required=True)
    ap.add_argument('--tokenizer', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--extra', action='append', default=[], help='extra raw strings (phoneme edge cases)')
    ap.add_argument('fixtures', nargs='+')
    a = ap.parse_args()
    sys.path.insert(0, str(Path(a.source) / 'src'))
    from vieneu_utils.phonemize_text import phonemize_text_with_emotions, normalize_to_chunks_v3_with_gaps
    from vieneu_utils.core_utils import max_expected_frames, syllable_count
    from tokenizers import Tokenizer
    tok = Tokenizer.from_file(a.tokenizer)
    n = 0
    with open(a.out, 'w', encoding='utf-8') as f:
        def put(text, chunk, ph):
            nonlocal n
            ids = tok.encode(ph, add_special_tokens=False).ids
            f.write(json.dumps(dict(text=text, chunk=chunk, ph=ph, ids=ids, maxf=max_expected_frames(ph),
                                    syl=syllable_count(ph), nfc=unicodedata.is_normalized('NFC', ph)),
                               ensure_ascii=False) + '\n')
            n += 1
        for fx in a.fixtures:
            for line in open(fx, encoding='utf-8'):
                text = json.loads(line).get('text', '')
                if not text:
                    continue
                chunks, _ = normalize_to_chunks_v3_with_gaps(text, max_chars=256)
                for ch in chunks:
                    put(text, ch, phonemize_text_with_emotions(ch))
        for raw in a.extra:
            put('', '', raw)
    print(json.dumps(dict(chunks=n)))


if __name__ == '__main__':
    main()
