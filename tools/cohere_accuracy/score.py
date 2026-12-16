#!/usr/bin/env python3
"""Score transcripts against accuracy/manifest.json.

Usage: score.py RESULTS.json [--manifest manifest.json] [--out scored.json] [--compare OTHER.json]

RESULTS.json is {"meta": {...}, "results": {"<manifest file>": {"text": "...", ...}}} (extra keys are kept).
Metric per language: corpus-level WER (sum of word edits / sum of reference words) for space-delimited languages,
CER (sum of character edits / sum of reference characters, whitespace removed) for zh, ja and ko.
jfk.wav is its own row (jfk); the "long" recordings are scored with the same rules as their own rows (long-<language>). _macro_avg_short is the plain mean of the 14 short-set language rates.

Normalisation (both reference and hypothesis). Cohere publishes no normaliser code (the model card says only
"our text normalization"), so this is the fallback the brief allows: Unicode NFKC, case-fold, delete apostrophes
(so "don't" and "dont" agree), turn every other punctuation or symbol character (Unicode categories P* and S*)
into a space, drop Arabic harakat marks, collapse runs of whitespace. Numbers, accents and spelling variants are
NOT normalised, so absolute error rates sit above Cohere's published FLEURS numbers; the score is meant for
comparing builds on the same set.
"""
import argparse, json, sys, unicodedata
from collections import defaultdict
from pathlib import Path

CHAR_LANGS = {"zh", "ja", "ko"}
HARAKAT = {chr(c) for c in range(0x064B, 0x0660)} | {"ٰ", "ـ"}


def normalise(text: str) -> str:
    text = unicodedata.normalize("NFKC", text).casefold()
    out = []
    for ch in text:
        if ch in "'’ʼ":
            continue
        if ch in HARAKAT:
            continue
        cat = unicodedata.category(ch)
        out.append(" " if cat[0] in "PS" else ch)
    return " ".join("".join(out).split())


def edits(ref, hyp):
    """Levenshtein distance between two sequences."""
    if not ref:
        return len(hyp)
    prev = list(range(len(hyp) + 1))
    for i, r in enumerate(ref, 1):
        cur = [i] + [0] * len(hyp)
        for j, h in enumerate(hyp, 1):
            cur[j] = min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (r != h))
        prev = cur
    return prev[-1]


def units(text, lang):
    text = normalise(text)
    return list(text.replace(" ", "")) if lang in CHAR_LANGS else text.split()


def score(results, manifest):
    groups = defaultdict(lambda: [0, 0, 0])  # key -> [edits, ref units, files]
    per_file = {}
    for item in manifest["files"]:
        res = results.get(item["file"])
        lang = item["language"]
        key = {"long": f"long-{lang}", "jfk": "jfk"}.get(item["kind"], lang)
        ref = units(item["reference"], lang)
        hyp = units(res["text"], lang) if res and res.get("text") is not None else None
        if hyp is None:
            per_file[item["file"]] = {"missing": True}
            groups[key][1] += len(ref)
            groups[key][0] += len(ref)
            groups[key][2] += 1
            continue
        e = edits(ref, hyp)
        groups[key][0] += e
        groups[key][1] += len(ref)
        groups[key][2] += 1
        per_file[item["file"]] = {"edits": e, "ref_units": len(ref), "rate": round(100 * e / max(1, len(ref)), 2)}
    table = {}
    for key, (e, n, files) in sorted(groups.items()):
        lang = "en" if key == "jfk" else key.split("-")[-1]
        table[key] = {"metric": "CER" if lang in CHAR_LANGS else "WER", "rate_pct": round(100 * e / max(1, n), 2),
                      "edits": e, "ref_units": n, "files": files}
    short = [v for k, v in table.items() if not k.startswith("long-") and k != "jfk"]
    table["_macro_avg_short"] = {"rate_pct": round(sum(v["rate_pct"] for v in short) / max(1, len(short)), 2), "languages": len(short)}
    return table, per_file


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("results")
    ap.add_argument("--manifest", default=str(Path(__file__).with_name("manifest.json")))
    ap.add_argument("--out")
    ap.add_argument("--compare", help="second results file: also print whether transcripts are identical per file")
    a = ap.parse_args()
    manifest = json.load(open(a.manifest))
    data = json.load(open(a.results))
    table, per_file = score(data["results"], manifest)
    for k, v in table.items():
        print(f"{k:12s} {v.get('metric', ''):4s} {v['rate_pct']:6.2f}" + (f"  ({v['edits']}/{v['ref_units']}, {v['files']} files)" if "edits" in v else ""))
    if a.compare:
        other = json.load(open(a.compare))["results"]
        diff = [f for f in data["results"] if (data["results"][f].get("text") or "") != (other.get(f, {}).get("text") or "")]
        print(f"transcripts differing from {a.compare}: {len(diff)} of {len(data['results'])}")
        for f in diff[:20]:
            print("  ", f)
    if a.out:
        json.dump({"meta": data.get("meta"), "table": table, "per_file": per_file}, open(a.out, "w"), ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()
