#!/usr/bin/env python3
"""Export the Maya normaliser's language tables for the native port (frontend/maya_norm.cc), from the reference
code itself with rules=True installed (mithi_tts.text_norm.rules / lexicon patches applied):

  card[n] = L.cardinal(n) for n < 10,000 and year[y] = L.year(y) for 1000 <= y < 2200 (exact function values: the
  language-specific sandhi / combining forms of every module are captured, not re-derived), plus the words the
  composition beyond 10,000 needs (Indo-Aryan LangBase rule), digit words, SYM, letters, unit abbreviations,
  templates and keyword sets. Build host only. -> <out>/maya_tables.json
"""
import argparse
import json
import os
import sys
import types
import importlib


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--assets", default="assets/mithi")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    sys.path.insert(0, a.assets)
    pkg = types.ModuleType("mithi_tts")
    pkg.__path__ = [os.path.join(a.assets, "mithi_tts")]
    sys.modules["mithi_tts"] = pkg
    from mithi_tts.text_norm import rules as R, lexicon as LX
    N = importlib.import_module("mithi_tts.text_norm.tn.normalize")
    R.install(True)
    LX.install(True)
    out = {"langs": {}, "street_words": sorted(N._STREET_WORDS), "id_keywords_en": sorted(N._ID_KEYWORDS_EN),
           "otp_words": sorted(N._OTP_INPUT_WORDS), "label_words_en": sorted(N._LABEL_WORDS_EN), "emoji_re": N._EMOJI_RE.pattern,
           "zw_strip": sorted(N._ZW_STRIP.keys())}
    for code in ["en", "hi", "bn", "gu", "kn", "ml", "mr", "or", "pa", "ta", "te"]:
        rc = N.resolve_language(code)
        L = N.language_table(rc)
        cls = type(L)
        overrides = [k for k in ("cardinal", "under_thousand", "hundreds", "two_digit", "year", "decimal",
                                 "attach_postposition", "digit") if k in cls.__dict__ or k in vars(L)]
        d = {
            "resolved": rc, "code": L.code, "class": cls.__name__, "overrides": overrides,
            "card": [L.cardinal(n) for n in range(10000)],
            "year": {str(y): L.year(y) for y in range(1000, 2200)},
            "ones": list(L.ONES), "hundred": L.HUNDRED, "thousand": L.THOUSAND, "lakh": L.LAKH, "crore": L.CRORE,
            "sym": dict(L.SYM), "letters": dict(L.LETTERS), "abbrev_units": dict(L.ABBREV_UNITS),
            "number_word": L.NUMBER_WORD, "year_words": list(L.YEAR_WORDS), "range": L.RANGE,
            "id_keywords": list(L.ID_KEYWORDS), "label_words": list(L.LABEL_WORDS),
            "decimal_probe": {f"{i}.{f}": L.decimal(i, f) for i in (0, 1, 7, 12, 99, 250, 2024) for f in ("5", "05", "25", "75")},
            "card_big_probe": {str(n): L.cardinal(n) for n in (10000, 12345, 99999, 100000, 250000, 800000, 1234567,
                                                                10000000, 12345678, 123456789)},
        }
        out["langs"][code] = d
    os.makedirs(a.out, exist_ok=True)
    p = os.path.join(a.out, "maya_tables.json")
    json.dump(out, open(p, "w", encoding="utf-8"), ensure_ascii=False)
    # per-language files: the native normaliser loads a language's tables on first use (memory: one language's
    # strings instead of eleven, and no 8 MB JSON DOM at init)
    common = {k: v for k, v in out.items() if k != "langs"}
    json.dump(common, open(os.path.join(a.out, "maya_tables_common.json"), "w", encoding="utf-8"), ensure_ascii=False)
    for code, d in out["langs"].items():
        json.dump(d, open(os.path.join(a.out, f"maya_tables_{code}.json"), "w", encoding="utf-8"), ensure_ascii=False)
    print(json.dumps({"out": p, "bytes": os.path.getsize(p),
                      "overrides": {k: v["overrides"] for k, v in out["langs"].items()},
                      "resolved": {k: v["resolved"] for k, v in out["langs"].items()}}, ensure_ascii=False))


if __name__ == "__main__":
    main()
