#!/usr/bin/env python3
"""Mithi text front end as an out-of-process helper for the Multimodal.cpp Mithi plugin (MITHI-15 bring-up form).

Why a separate process: the front end is the publisher's Python (Maya text normaliser, misaki G2P with spaCy
en_core_web_sm, espeak-ng via misaki's EspeakG2P/EspeakFallback). espeak-ng is GPL, so it may only run out of process
and the C++ engine stays free of Python. No torch is imported here.

Protocol: one JSON object per line on stdin, one JSON object per line on stdout (UTF-8).
  request : {"id": <int>, "text": <str>, "lang": "en", "max_phonemes": 400}
  response: {"id": <int>, "pieces": [piece, ...]}  or  {"id": <int>, "error": <str>}
  piece   : {"ids": [...], "tok_word": [...], "has_words": 0|1, "n_words": n, "sp_ids": [...], "sp_owner": [...],
             "n_ps": len(phoneme string)}
Exactly the products Mithi.synthesize() / synth_sentence() compute before any model runs (mithi_tts/tts.py:66-123):
  pieces = frontend.split_text(text, lang, max_phonemes)       (whitespace-collapsed, Odia fix-up)
  norm, ps = frontend.phonemes(piece, lang)                     (memoised: split_text() already computed it)
  ids = [0, *vocab[c] for c in ps if c in vocab, 0]             (kokoro_config.json vocab, as tts.py:73)
  words = frontend.words_of(piece, norm); tok_word, n_groups = frontend.token_words(ids)
  has_words = n_groups == len(words); sp_ids/sp_owner = IndicTextEncoder.pieces(words) (old2new remap)
usage: mithi_fe_helper.py --assets assets/mithi
"""
import argparse
import json
import locale
import os
import sys
import types
import unicodedata


def windows_utf8_paths():
    """Open the libraries' files under a folder such as C:\\Users\\jörg: this python.exe reads narrow paths in the ANSI
    code page. A UTF-8 C locale covers sentencepiece. espeak-ng calls the ANSI Windows API, which only a relative ASCII
    path gets through, and phonemizer makes every data path absolute on the way."""
    import espeakng_loader
    from phonemizer.backend.espeak.api import EspeakAPI

    locale.setlocale(locale.LC_CTYPE, ".UTF8")
    os.chdir(os.path.dirname(espeakng_loader.get_data_path()))
    init = EspeakAPI.__init__
    EspeakAPI.__init__ = lambda self, library, data_path: init(self, library, "espeak-ng-data")


def load_frontend(assets):
    """Import mithi_tts.frontend without running mithi_tts/__init__.py (which imports torch via tts.py)."""
    pkg_dir = os.path.join(assets, "mithi_tts")
    pkg = types.ModuleType("mithi_tts")
    pkg.__path__ = [pkg_dir]
    sys.modules["mithi_tts"] = pkg
    import importlib
    return importlib.import_module("mithi_tts.frontend")


def preprocess(text):   # mithi_tts/indic_encoder.py:23-25 (no torch there; copied to avoid importing torch)
    text = unicodedata.normalize("NFKD", " ".join(text.split()))
    return "".join(c for c in text if not unicodedata.combining(c)).lower()


class FrontEnd:
    def __init__(self, assets):
        import numpy as np
        import sentencepiece as spm
        self.fe = load_frontend(assets)
        m = os.path.join(assets, "model")
        if not os.path.isdir(m):
            m = assets
        self.vocab = json.load(open(os.path.join(m, "kokoro_config.json"), encoding="utf-8"))["vocab"]
        enc = os.path.join(m, "indic_encoder")
        self.sp = spm.SentencePieceProcessor(model_file=os.path.join(enc, "spiece.model"))
        self.old2new = np.load(os.path.join(enc, "old2new.npy"))
        self.CLS, self.SEP = 2, 3

    def pieces_of(self, words):   # IndicTextEncoder.pieces (indic_encoder.py:36-44)
        ids, owner = [self.CLS], [-1]
        for w, word in enumerate(words):
            p = self.sp.encode(preprocess(word))
            ids += p
            owner += [w] * len(p)
        ids.append(self.SEP)
        owner.append(-1)
        return [int(self.old2new[i]) for i in ids], owner

    def run(self, text, lang, max_phonemes):
        fe = self.fe
        if lang not in fe.LANGS:
            raise ValueError(f"unknown language {lang}")
        if not text or not text.strip():
            raise ValueError("empty text")
        memo = {}
        orig = fe.phonemes

        def phon(t, lg):
            k = (t, lg)
            if k not in memo:
                memo[k] = orig(t, lg)
            return memo[k]

        fe.phonemes = phon       # split_text() looks phonemes() up through the module global
        try:
            pieces = fe.split_text(text, lang, max_phonemes)
        finally:
            fe.phonemes = orig
        out = []
        for p in pieces:
            norm, ps = phon(p, lang)
            ids = [0, *[i for i in map(self.vocab.get, ps) if i is not None], 0]
            words = fe.words_of(p, norm)
            tok_word, n_groups = fe.token_words(ids)
            has = n_groups == len(words)
            sp_ids, sp_owner = self.pieces_of(words) if has else ([], [])
            out.append({"ids": ids, "tok_word": tok_word, "has_words": int(has), "n_words": len(words),
                        "sp_ids": sp_ids, "sp_owner": sp_owner, "n_ps": len(ps)})
        return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--assets", required=True)
    ap.add_argument("--warm", default="en", help="comma list of languages whose G2P is loaded at start")
    a = ap.parse_args()
    if sys.platform == "win32":
        a.assets = os.path.abspath(a.assets)
        windows_utf8_paths()
    fe = FrontEnd(a.assets)
    for lg in filter(None, a.warm.split(",")):
        fe.run("Hello there." if lg == "en" else "नमस्ते", lg, 400)
    sys.stdout.write(json.dumps({"ready": True, "pid": os.getpid()}) + "\n")
    sys.stdout.flush()
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        rid = None
        try:
            req = json.loads(line)
            rid = req.get("id")
            res = {"id": rid, "pieces": fe.run(req["text"], req.get("lang", "en"), int(req.get("max_phonemes", 400)))}
        except Exception as e:   # one bad request never kills the helper
            res = {"id": rid, "error": f"{type(e).__name__}: {e}"[:300]}
        sys.stdout.write(json.dumps(res, ensure_ascii=False, separators=(",", ":")) + "\n")
        sys.stdout.flush()


if __name__ == "__main__":
    main()
