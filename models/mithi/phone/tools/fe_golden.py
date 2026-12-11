#!/usr/bin/env python3
"""Reference (publisher) Mithi front-end products, stage by stage, for native-front-end parity (MITHI-05 lite).

For every input {id, text, lang} it records, from the UNMODIFIED publisher code (mithi_tts.frontend + text_norm +
misaki + phonemizer/espeak-ng + sentencepiece):
  norm       Maya normaliser output (normalize_text(text, lang))
  g2p        every G2P call made while phonemising: [engine, input, output]  (engine = lang code or "en")
  en_tokens  for each English (misaki) call: spaCy tokens [text, tag, whitespace] and misaki output tokens
  ps         the phoneme string (frontend._phonemize)
  ids        Kokoro ids (vocab lookup, BOS/EOS 0) as synth_sentence builds them
  words      words_of(text, norm); tok_word / n_groups from token_words(ids)
  sp_ids / sp_owner   IndicBERT SentencePiece ids (after old2new) and word owners (IndicTextEncoder.pieces)
  pieces     split_text(text, lang, 400)
Writes JSONL. Run on the build host only.

usage: fe_golden.py --assets assets/mithi --inp corpus.jsonl --out golden.jsonl [--no-pieces]
"""
import argparse
import json
import os
import sys
import time


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--assets", required=True)
    ap.add_argument("--inp", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--no-pieces", action="store_true")
    a = ap.parse_args()
    sys.path.insert(0, a.assets)
    import numpy as np
    import sentencepiece as spm
    from mithi_tts import frontend as fe
    from mithi_tts.indic_encoder import preprocess, CLS, SEP

    kcfg = json.load(open(os.path.join(a.assets, "kokoro_config.json"), encoding="utf-8"))
    vocab = kcfg["vocab"]
    sp = spm.SentencePieceProcessor(model_file=os.path.join(a.assets, "indic_encoder", "spiece.model"))
    old2new = np.load(os.path.join(a.assets, "indic_encoder", "old2new.npy"))

    log = []

    def wrap(lang):
        g = fe._g2p[lang]
        if getattr(g, "_wrapped", False):
            return
        orig = g.__call__

        class W:
            _wrapped = True

            def __init__(self, inner):
                self.inner = inner

            def __call__(self, text):
                r = self.inner(text)
                rec = ["en" if lang == "en" else lang, text, r[0]]
                if lang == "en":
                    toks = r[1]
                    doc = self.inner.nlp(self.inner.preprocess(text)[0])
                    rec.append([[t.text, t.tag_, t.whitespace_] for t in doc])
                    rec.append([[t.text, t.tag, t.whitespace, t.phonemes] for t in toks])
                log.append(rec)
                return r

            def __getattr__(self, k):
                return getattr(self.inner, k)
        fe._g2p[lang] = W(g)

    n = 0
    t0 = time.time()
    with open(a.inp, encoding="utf-8") as f, open(a.out, "w", encoding="utf-8") as out:
        for line in f:
            if not line.strip():
                continue
            r = json.loads(line)
            text, lang = r["text"], r.get("lang", "en")
            if lang not in fe._g2p or "en" not in fe._g2p:
                fe._init_g2p(lang)
            wrap("en")
            if lang != "en":
                wrap(lang)
            log.clear()
            rec = {"id": r["id"], "lang": lang, "text": text}
            try:
                norm, ps = fe.phonemes(text, lang)
                rec["norm"], rec["ps"] = norm, ps
                rec["g2p"] = [x[:3] for x in log]
                rec["en_tokens"] = [x[3:] for x in log if x[0] == "en"]
                ids = [0, *[i for i in map(vocab.get, ps) if i is not None], 0]
                rec["ids"] = ids
                words = fe.words_of(text, norm)
                tw, ng = fe.token_words(ids)
                rec["words"], rec["tok_word"], rec["n_groups"] = words, tw, ng
                spi, own = [CLS], [-1]
                for w, word in enumerate(" ".join(words).split()):
                    p = sp.encode(preprocess(word))
                    spi += p
                    own += [w] * len(p)
                spi.append(SEP)
                own.append(-1)
                rec["sp_raw"] = spi
                rec["sp_ids"] = [int(old2new[i]) for i in spi]
                rec["sp_owner"] = own
                rec["sp_pre"] = [preprocess(w) for w in " ".join(words).split()]
                if not a.no_pieces:
                    log.clear()
                    rec["pieces"] = fe.split_text(text, lang, 400)
            except Exception as e:  # recorded, never hidden
                rec["error"] = f"{type(e).__name__}: {e}"
            out.write(json.dumps(rec, ensure_ascii=False) + "\n")
            n += 1
    print(json.dumps({"n": n, "s": round(time.time() - t0, 1), "out": a.out}))


if __name__ == "__main__":
    main()
