#!/usr/bin/env python3
"""Lean out-of-process misaki G2P helper for the kokoro plugin (same length-prefixed frame protocol as
models/kokoro/frontend/misaki_helper.py, which it replaces through options_json "g2p_cmd").

Why: the shared helper imports `kokoro` for KPipeline, which imports torch (+transformers): ~500 MB RSS per helper
process, for a text-only job. This helper reproduces KPipeline's English text path (kokoro 0.9.4, pipeline.py,
Apache-2.0: `__call__` lang a/b, `en_tokenize`, `waterfall_last`, `tokens_to_ps`, `tokens_to_text`) on top of the
same pinned misaki G2P (en.G2P(trf=False, british=..., fallback=espeak.EspeakFallback(...), unk='')), and blocks the
torch import so spaCy/thinc never load it. Its chunks are checked equal to KPipeline(model=False) on the fixture
corpus (models/kokoro/cpu/tools/g2p_lite_check.py) before it is used for any measurement.

  frame    = 4-byte little-endian length + UTF-8 JSON
  request  = {"id": n, "lang": "a", "text": "..."}
  response = {"id": n, "phonemes": "<first chunk>", "chunks": ["...", ...], "error": null}
  startup  = one frame {"id": 0, "ready": true, "langs": [...], "versions": {...}}
The helper exits when its stdin closes.
"""
import json
import os
import re
import struct
import sys

sys.modules['torch'] = None          # thinc/spaCy probe `import torch`; None makes it an ImportError (not loaded)
sys.modules['transformers'] = None

LIMIT = 510


def tokens_to_ps(tokens):
    return ''.join(t.phonemes + (' ' if t.whitespace else '') for t in tokens).strip()


def tokens_to_text(tokens):
    return ''.join(t.text + t.whitespace for t in tokens).strip()


def waterfall_last(tokens, next_count, waterfall=('!.?…', ':;', ',—'), bumps=(')', '”')):
    for w in waterfall:
        z = next((i for i, t in reversed(list(enumerate(tokens))) if t.phonemes in set(w)), None)
        if z is None:
            continue
        z += 1
        if z < len(tokens) and tokens[z].phonemes in bumps:
            z += 1
        if next_count - len(tokens_to_ps(tokens[:z])) <= LIMIT:
            return z
    return len(tokens)


def en_tokenize(tokens):
    tks = []
    pcount = 0
    for t in tokens:
        t.phonemes = '' if t.phonemes is None else t.phonemes
        next_ps = t.phonemes + (' ' if t.whitespace else '')
        next_pcount = pcount + len(next_ps.rstrip())
        if next_pcount > LIMIT:
            z = waterfall_last(tks, next_pcount)
            ps = tokens_to_ps(tks[:z])
            yield ps
            tks = tks[z:]
            pcount = len(tokens_to_ps(tks))
            if not tks:
                next_ps = next_ps.lstrip()
        tks.append(t)
        pcount += len(next_ps)
    if tks:
        yield ''.join(tokens_to_ps(tks)).strip()


def phonemize(g2p, text, split_pattern=r'\n+'):
    out = []
    for graphemes in re.split(split_pattern, text.strip()):
        if not graphemes.strip():
            continue
        _, tokens = g2p(graphemes)
        for ps in en_tokenize(tokens):
            if not ps:
                continue
            if len(ps) > LIMIT:
                ps = ps[:LIMIT]
            out.append(ps)
    return out


def make_g2p(lang):
    from misaki import en, espeak
    try:
        fallback = espeak.EspeakFallback(british=lang == 'b')
    except Exception:  # as KPipeline: OOD words are skipped without eSpeak
        fallback = None
    return en.G2P(trf=False, british=lang == 'b', fallback=fallback, unk='')


def main() -> int:
    proto = os.fdopen(os.dup(1), 'wb')
    os.dup2(2, 1)
    sys.stdout = sys.stderr
    inp = sys.stdin.buffer
    langs = [x for x in os.environ.get('MM_KOKORO_G2P_LANGS', 'a').split(',') if x in ('a', 'b')]
    import misaki
    g2ps = {lang: make_g2p(lang) for lang in langs}
    for g in g2ps.values():
        phonemize(g, 'Warm up the phonemizer, please.')

    def send(obj) -> None:
        b = json.dumps(obj, ensure_ascii=False, separators=(',', ':')).encode('utf-8')
        proto.write(struct.pack('<I', len(b)) + b)
        proto.flush()

    def read_exact(n: int):
        buf = b''
        while len(buf) < n:
            chunk = inp.read(n - len(buf))
            if not chunk:
                return None
            buf += chunk
        return buf

    send({'id': 0, 'ready': True, 'langs': langs,
          'versions': {'misaki': getattr(misaki, '__version__', '?'), 'helper': 'misaki_lite_helper (KPipeline 0.9.4 text path)'}})
    while True:
        head = read_exact(4)
        if head is None:
            return 0
        (n,) = struct.unpack('<I', head)
        if n > (64 << 20):
            return 2
        body = read_exact(n)
        if body is None:
            return 0
        rid = 0
        try:
            req = json.loads(body.decode('utf-8'))
            rid = int(req.get('id', 0))
            lang = req.get('lang', 'a')
            if lang not in g2ps:
                raise ValueError('language %r not loaded (MM_KOKORO_G2P_LANGS)' % lang)
            chunks = phonemize(g2ps[lang], req['text'])
            send({'id': rid, 'phonemes': chunks[0] if chunks else '', 'chunks': chunks, 'error': None})
        except Exception as e:  # report, keep serving
            send({'id': rid, 'phonemes': '', 'chunks': [], 'error': (type(e).__name__ + ': ' + str(e))[:500]})


if __name__ == '__main__':
    sys.exit(main())
