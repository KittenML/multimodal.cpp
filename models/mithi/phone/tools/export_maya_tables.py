#!/usr/bin/env python3
"""Export the Maya normaliser's data for the native port (frontend/maya_norm.cc) from the reference code itself, with
rules=True installed (mithi_tts.text_norm.rules / lexicon patches applied). Runs where the model pack is prepared.

Per language (maya_tables_<code>.json): every data attribute of its table, the vocabulary its Normalizer builds, and
the number words the port does not compose itself: card[n] = cardinal(n) for n < 10,000 (so each language's sandhi is
the reference's), year(y) where it differs from cardinal(y), and decade(). maya_tables_common.json holds the shared
word lists and the patterns of rules.py.
"""
import argparse
import importlib
import json
import os
import re
import sys
import types

LANGS = ["en", "hi", "bn", "gu", "kn", "ml", "mr", "or", "pa", "ta", "te"]


def plain(value):
    if isinstance(value, dict):
        return {str(k): plain(v) for k, v in value.items()}
    if isinstance(value, (set, frozenset)):
        return sorted(plain(v) for v in value)
    if isinstance(value, (list, tuple)):
        return [plain(v) for v in value]
    return value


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
    os.makedirs(a.out, exist_ok=True)

    def write(name, data):
        with open(os.path.join(a.out, name), "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False)

    pattern = lambda p: [p.pattern, bool(p.flags & re.IGNORECASE)]
    write("maya_tables_common.json", {
        "street_words": plain(N._STREET_WORDS), "acronyms": plain(N._ACRONYM_WHITELIST),
        "unit_initialisms": plain(N._UNIT_INITIALISMS), "en_scales": plain(N._EN_SCALES),
        "paisa_words": plain(N._PAISA_INPUT_WORDS), "tamil_months": N._TAMIL_MONTHS,
        "tamil_ordinals": N._TAMIL_ORDINALS, "currency_codes": N.Normalizer._CURRENCY_CODE_KEYS,
        "elements": plain(N.Normalizer._ELEMENTS), "chemicals": plain(N.Normalizer._CHEM_WHITELIST),
        "emoji_re": N._EMOJI_RE.pattern, "uri_re": pattern(R._URI_RE), "expiry_re": pattern(R._EXPIRY_RE),
        "date_re": pattern(R._DATE_RE), "pin_re": pattern(R._PIN_RE), "amount_after_re": pattern(R._AMOUNT_AFTER),
        "currency_before_re": pattern(R._CURRENCY_BEFORE), "number_word_before_re": pattern(R._NUMBER_WORD_BEFORE),
        "rules_tamil_months": R._TA_MONTHS, "uri_acronyms": plain(R._URI_ACRONYMS),
        "uri_prefixes": list(R._URI_ACR_PREFIX), "uri_suffixes": list(R._URI_ACR_SUFFIX),
        "spell_units": plain(R._SPELL_UNITS), "dash": R.DASH,
    })
    for code in LANGS:
        L = N.language_table(code)
        vocab = {k: plain(getattr(L, k)) for k in dir(L)
                 if (k.isupper() or k[:1] == "_" and k[1:].isupper()) and not callable(getattr(L, k))}
        z = N.Normalizer(L)
        write(f"maya_tables_{code}.json", {
            "code": L.code, "vocab": vocab,
            "patterns": {k: getattr(z, "_" + k) for k in
                         ("period_re", "marker_re", "month_re", "scale_re", "ord_suffix_re", "currency_re",
                          "minute_re")},
            "month_lookup": z._month_lookup, "id_keywords": plain(z._id_keywords),
            "label_words": plain(z._label_words), "ratio_keywords": plain(z._ratio_kws),
            "card": [L.cardinal(n) for n in range(10000)],
            "year": {str(y): L.year(y) for y in range(10000) if L.year(y) != L.cardinal(y)},
            "decade": [[L.decade(t, False), L.decade(t, True)] for t in range(0, 100, 10)],
        })
    print(json.dumps({"out": a.out, "languages": LANGS}))


if __name__ == "__main__":
    main()
