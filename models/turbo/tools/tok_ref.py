"""Reference text front end ids (punc_norm + the bundled HF tokenizer), for the C++ tokenizer parity check.
usage: python tok_ref.py --assets assets/turbo --in fixtures.jsonl --out ref_ids.jsonl [--limit N]
Compare: turbo-cli tokenize --pack <pack> --in fixtures.jsonl --out ours.jsonl ; python tok_cmp.py ref ours
"""
import argparse
import json


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--assets', required=True)
    ap.add_argument('--in', dest='inp', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--limit', type=int, default=0)
    a = ap.parse_args()
    from transformers import AutoTokenizer
    from chatterbox.tts_turbo import punc_norm
    tok = AutoTokenizer.from_pretrained(a.assets)
    n = 0
    with open(a.inp) as f, open(a.out, 'w') as o:
        for line in f:
            if not line.strip():
                continue
            t = json.loads(line)['text']
            norm = punc_norm(t)
            ids = tok(norm, return_tensors='pt', padding=True, truncation=True).input_ids[0].tolist()
            o.write(json.dumps({'text': t, 'norm': norm, 'ids': ids}) + '\n')
            n += 1
            if a.limit and n >= a.limit:
                break
    print(n)


if __name__ == '__main__':
    main()
