#!/usr/bin/env python3
"""Frontend parity: native libvieneu_frontend.so vs the vendor Python frontend (VieNeu-TTS @22dd2ef).

Runs in the vendor venv. For every text: chunks + gaps (normalize_to_chunks_v3_with_gaps), phonemes per chunk
(phonemize_text_with_emotions), token ids (tokenizer.encode(..., add_special_tokens=False)) and
max_expected_frames must be identical (VIENEU-20 gate: 0 diffs).
usage: frontend_parity.py --lib libvieneu_frontend.so --source VENDOR_CODE --assets ASSETS --sea-bin sea_g2p.bin
                          --fixtures a.jsonl[,b.jsonl] [--fuzz N] --out parity.json
"""
import argparse, ctypes, json, random, sys, time
from pathlib import Path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--lib', required=True); ap.add_argument('--source', required=True)
    ap.add_argument('--assets', required=True); ap.add_argument('--sea-bin', required=True)
    ap.add_argument('--fixtures', required=True); ap.add_argument('--fuzz', type=int, default=0)
    ap.add_argument('--max-chars', default='256,128,64'); ap.add_argument('--out', required=True)
    a = ap.parse_args()
    sys.path.insert(0, str(Path(a.source) / 'src')); sys.path.insert(0, a.source)
    from vieneu_utils.phonemize_text import normalize_to_chunks_v3_with_gaps, phonemize_text_with_emotions
    from vieneu_utils.core_utils import max_expected_frames
    from tokenizers import Tokenizer
    tok = Tokenizer.from_file(str(Path(a.assets) / 'model/onnx_update/tokenizer.json'))
    lib = ctypes.CDLL(a.lib)
    lib.vnfe_create.restype = ctypes.c_void_p; lib.vnfe_create.argtypes = [ctypes.c_char_p, ctypes.c_char_p]
    lib.vnfe_debug.restype = ctypes.c_void_p
    lib.vnfe_debug.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_int, ctypes.c_int, ctypes.c_int]
    lib.vnfe_string_free.argtypes = [ctypes.c_void_p]
    lib.vnfe_last_error.restype = ctypes.c_char_p
    fe = lib.vnfe_create(a.sea_bin.encode(), str(Path(a.assets) / 'model/onnx_update/tokenizer.json').encode())
    if not fe:
        raise SystemExit('vnfe_create: ' + lib.vnfe_last_error().decode())

    def native(text, mc, what):
        p = lib.vnfe_debug(fe, text.encode(), mc, 20, what)
        if not p:
            return None
        s = ctypes.string_at(p).decode(); lib.vnfe_string_free(p)
        return s

    texts = []
    for f in a.fixtures.split(','):
        for line in Path(f).read_text(encoding='utf-8').splitlines():
            if line.strip():
                d = json.loads(line); texts.append(d.get('text') or d.get('input') or '')
    if a.fuzz:
        rng = random.Random(1234)
        pool = [t for t in texts if t]
        extra = ['[cười] Thế à? Ừ.', 'Anh ấy nói: "Đi đâu vậy?" rồi bỏ đi.', 'Giá 4.200,5 điểm lúc 8:30 sáng 12/11/2026.',
                 'Xin chào!\n\nĐoạn hai... [thở dài] thôi được.', '<|emotion_2|> Vâng.', 'A', '', '   ', '(mở ngoặc chưa đóng. Câu hai!',
                 'Email abc\x40xyz.com và https://vieneu.io/a-b?x=1 nhé.', 'H2O, CO2 và 10⁻³ mol.', 'Ồ', '!!!', 'Một, hai, ba, bốn.']
        for i in range(a.fuzz):
            k = rng.randint(1, 6)
            parts = [rng.choice(pool) for _ in range(k)]
            sep = rng.choice([' ', '\n', '\n\n', ' [cười] ', ' — ', '; '])
            s = sep.join(parts)
            if rng.random() < 0.3:
                s = s[: rng.randint(1, max(1, len(s)))]
            texts.append(s)
        texts += extra
    mcs = [int(x) for x in a.max_chars.split(',')]
    diffs, n, t0 = [], 0, time.time()
    for text in texts:
        for mc in mcs:
            n += 1
            ch, gp = normalize_to_chunks_v3_with_gaps(text, max_chars=mc)
            ph = [phonemize_text_with_emotions(c) for c in ch]
            ids = [f"{max_expected_frames(p)}|" + ' '.join(map(str, tok.encode(p, add_special_tokens=False).ids)) for p in ph]
            ref = ['\n'.join(ch), '\n'.join(gp), '\n'.join(ph), '\n'.join(ids)]
            for what in range(4):
                got = native(text, mc, what)
                if got != ref[what]:
                    diffs.append({'text': text, 'max_chars': mc, 'what': ['chunks', 'gaps', 'phonemes', 'ids'][what],
                                  'ref': ref[what][:2000], 'got': (got or '<null>')[:2000]})
                    break
    out = {'cases': n, 'texts': len(texts), 'diffs': len(diffs), 'first_diffs': diffs[:20], 'seconds': time.time() - t0}
    Path(a.out).write_text(json.dumps(out, ensure_ascii=False, indent=1))
    print(json.dumps({k: out[k] for k in ['cases', 'texts', 'diffs', 'seconds']}))


if __name__ == '__main__':
    main()
