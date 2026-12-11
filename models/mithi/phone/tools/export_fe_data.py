#!/usr/bin/env python3
"""Export the data the native front end needs from the reference packages (build host only).

  <out>/us_gold.json, us_silver.json   misaki 0.9.4 lexicons (copied byte for byte)
  <out>/spacy_en.json                  en_core_web_sm 3.8.0 tokenizer (prefix/suffix/infix/url patterns, special
                                       cases with ORTH/NORM, the special-case phrase-matcher keys), NORM lookup
                                       tables, StringStore symbol ids, tagger labels, layer shapes
  <out>/spacy_en.f32                   tok2vec + tagger weights (float32, order listed in spacy_en.json "params")
  <out>/spacy_check.jsonl (--check)    per-text tokens, feature ids and tags from spaCy for the C++ parity test
"""
import argparse
import inspect
import json
import os
import shutil
import sys

import numpy as np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--check", nargs="*", default=[])
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    import misaki
    import spacy
    from spacy.attrs import NORM, PREFIX, SUFFIX, SHAPE, SPACY, IS_SPACE
    from spacy.symbols import IDS
    d = os.path.join(os.path.dirname(misaki.__file__), "data")
    for f in ("us_gold.json", "us_silver.json"):
        shutil.copyfile(os.path.join(d, f), os.path.join(a.out, f))
    nlp = spacy.load("en_core_web_sm", enable=["tok2vec", "tagger"])
    tok = nlp.tokenizer
    meta = {"spacy": spacy.__version__, "pipeline": nlp.pipe_names}
    meta["prefix"] = tok.prefix_search.__self__.pattern if tok.prefix_search else None
    meta["suffix"] = tok.suffix_search.__self__.pattern if tok.suffix_search else None
    meta["infix"] = tok.infix_finditer.__self__.pattern if tok.infix_finditer else None
    meta["token_match"] = tok.token_match.__self__.pattern if tok.token_match else None
    meta["url_match"] = tok.url_match.__self__.pattern if tok.url_match else None
    meta["faster_heuristics"] = bool(tok.faster_heuristics)
    rules = {}
    for k, subs in tok.rules.items():
        rules[k] = [[s.get(65, s.get("ORTH")) if isinstance(s, dict) else None, None] for s in subs]
        out = []
        for s in subs:
            orth = s.get("ORTH", s.get(65))
            norm = s.get("NORM", s.get(67))
            out.append([orth, norm])
        rules[k] = out
    meta["rules"] = rules
    # which special cases are in the phrase matcher (same predicate as Tokenizer.add_special_case)
    matcher = []
    for k in tok.rules:
        if (not tok.faster_heuristics or tok.find_prefix(k) or tok.find_infix(k) or tok.find_suffix(k) or " " in k):
            matcher.append([k, [t.text for t in tok._tokenize_affixes(k, False)] if hasattr(tok, "_tokenize_affixes") else None])
    meta["special_matcher"] = matcher
    # NORM getter chain (util.add_lookups closures) -> tables in lookup order
    g = nlp.vocab.lex_attr_getters[NORM]
    tables = []
    seen = set()

    def walk(fn, depth=0):
        if depth > 6 or id(fn) in seen:
            return
        seen.add(id(fn))
        cv = inspect.getclosurevars(fn) if callable(fn) and hasattr(fn, "__code__") else None
        if cv is None:
            return
        for name, v in list(cv.nonlocals.items()):
            if isinstance(v, (list, tuple)):
                for t in v:
                    if hasattr(t, "items") and not callable(t):
                        tables.append(dict(t.items()))
            elif callable(v):
                walk(v, depth + 1)
    walk(g)
    meta["norm_getter"] = repr(g)[:300]
    from spacy.lang.norm_exceptions import BASE_NORMS
    meta["base_norms"] = dict(BASE_NORMS)
    meta["norm_tables"] = tables
    lk = nlp.vocab.lookups
    meta["lookups_tables"] = list(lk.tables)
    if lk.has_table("lexeme_norm"):
        meta["lexeme_norm"] = dict(lk.get_table("lexeme_norm").items())
    meta["symbols"] = {k: int(v) for k, v in IDS.items() if isinstance(k, str)}
    tagger = nlp.get_pipe("tagger")
    meta["labels"] = list(tagger.labels)
    # weights
    t2v = nlp.get_pipe("tok2vec").model
    params = []
    blob = []
    for node in t2v.walk():
        for pname in node.param_names:
            if node.has_param(pname):
                arr = node.get_param(pname).astype(np.float32)
                params.append({"node": node.name, "id": node.id, "param": pname, "shape": list(arr.shape),
                               "attrs": {k: (v if isinstance(v, (int, float, str, bool)) else repr(v))
                                         for k, v in node.attrs.items()}})
                blob.append(np.ascontiguousarray(arr).ravel())
    for node in tagger.model.walk():
        if node.name.startswith("softmax"):
            for pname in node.param_names:
                arr = node.get_param(pname).astype(np.float32)
                params.append({"node": node.name, "id": node.id, "param": pname, "shape": list(arr.shape), "attrs": {}})
                blob.append(np.ascontiguousarray(arr).ravel())
    meta["params"] = params
    meta["tok2vec_tree"] = [(n.name, n.id, dict((k, repr(v)) for k, v in n.attrs.items())) for n in t2v.walk()]
    np.concatenate(blob).astype("<f4").tofile(os.path.join(a.out, "spacy_en.f32"))
    json.dump(meta, open(os.path.join(a.out, "spacy_en.json"), "w", encoding="utf-8"), ensure_ascii=False)
    print(json.dumps({"params": len(params), "floats": int(sum(b.size for b in blob)), "rules": len(rules),
                      "matcher": len(matcher), "norm_tables": [len(t) for t in tables], "labels": len(meta["labels"]),
                      "lookups": meta["lookups_tables"], "base_norms": len(meta["base_norms"]),
                      "lexeme_norm": len(meta.get("lexeme_norm", {}))}))
    # parity data
    if a.check:
        n = 0
        with open(os.path.join(a.out, "spacy_check.jsonl"), "w", encoding="utf-8") as f:
            for path in a.check:
                for line in open(path, encoding="utf-8"):
                    r = json.loads(line)
                    for call in r.get("g2p", []):
                        if call[0] != "en":
                            continue
                        text = misaki.en.G2P.preprocess(call[1])[0] if hasattr(misaki, "en") else call[1]
                        doc = nlp(text)
                        arr = doc.to_array([NORM, PREFIX, SUFFIX, SHAPE, SPACY, IS_SPACE])
                        f.write(json.dumps({"text": text, "tokens": [[t.text, t.whitespace_, t.norm_, t.prefix_, t.suffix_,
                                                                      t.shape_, t.tag_] for t in doc],
                                            "feats": [[str(int(x)) for x in row] for row in arr]},
                                           ensure_ascii=False) + "\n")
                        n += 1
        print(json.dumps({"check_docs": n}))


if __name__ == "__main__":
    import misaki.en  # noqa: F401  (registers misaki.en for preprocess)
    main()
