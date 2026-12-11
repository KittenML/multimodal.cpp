#!/usr/bin/env python3
"""Out-of-process misaki G2P helper for the Multimodal.cpp `kokoro` plugin (length-prefixed frame protocol, vc/frontend.h).

The plugin (C++) starts N of these with posix_spawn and talks to each over its stdin/stdout:
  frame    = 4-byte little-endian length + UTF-8 JSON
  request  = {"id": n, "lang": "a", "text": "..."}
  response = {"id": n, "phonemes": "<first chunk>", "chunks": ["...", ...], "error": null}
  startup  = one frame {"id": 0, "ready": true, "langs": [...], "versions": {...}}

`chunks` are exactly the phoneme strings of KPipeline(lang_code, model=False)(text) from the pinned reference front
end (kokoro 0.9.4 / misaki 0.9.4: newline split, 510-phoneme waterfall chunking), so token ids and the voice row
(pack[len(ps) - 1]) match the PyTorch reference. misaki falls back to eSpeak-ng (GPL) for out-of-vocabulary words,
which is why this runs out of process: the Multimodal.cpp library itself links no GPL code.
This helper implements the Python Misaki frontend.

The helper exits when its stdin closes (the plugin unloaded or the server died).
"""
import json
import os
import struct
import sys


def main() -> int:
    # Keep the protocol channel private: library prints (spaCy, misaki warnings) must not corrupt it.
    proto = os.fdopen(os.dup(1), 'wb')  # buffered: write() sends every byte, flush() per frame
    os.dup2(2, 1)
    sys.stdout = sys.stderr
    inp = sys.stdin.buffer

    langs = [x for x in os.environ.get('MM_KOKORO_G2P_LANGS', 'a').split(',') if x]
    os.environ.setdefault('HF_HUB_OFFLINE', '1')
    import torch  # kokoro imports torch; keep it to one thread per helper
    torch.set_num_threads(1)
    import kokoro
    import misaki
    from kokoro import KPipeline

    pipes = {lang: KPipeline(lang_code=lang, repo_id='hexgrad/Kokoro-82M', model=False) for lang in langs}
    for p in pipes.values():
        for _ in p('Warm up the phonemizer, please.'):
            pass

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
          'versions': {'kokoro': getattr(kokoro, '__version__', '?'), 'misaki': getattr(misaki, '__version__', '?')}})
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
            if lang not in pipes:
                raise ValueError('language %r not loaded (MM_KOKORO_G2P_LANGS)' % lang)
            chunks = [r.phonemes for r in pipes[lang](req['text'])]
            send({'id': rid, 'phonemes': chunks[0] if chunks else '', 'chunks': chunks, 'error': None})
        except Exception as e:  # report, keep serving
            send({'id': rid, 'phonemes': '', 'chunks': [], 'error': (type(e).__name__ + ': ' + str(e))[:500]})


if __name__ == '__main__':
    sys.exit(main())
