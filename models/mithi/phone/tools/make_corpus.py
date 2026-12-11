#!/usr/bin/env python3
"""Front-end parity corpus (MITHI-05 lite) for the native Mithi front end.

  en : board fixtures load-en (2,048), quality-en-v1 (40), quality-en (20), tuning-en (8), open-en (first N)
  10 Indic languages: FLEURS test transcriptions (raw, with digits and punctuation; google/fleurs @ 70bb2e84,
       CC-BY-4.0), first N rows of data/<lang>_in/test.tsv in file order
  adversarial: a small hand-written set (numbers, dates, currency, Latin runs inside Indic text, nukta, matras)
Writes <out>/<name>.jsonl with {id, text, lang}. Run on the build host.
"""
import argparse
import csv
import json
import os
import urllib.request

REPO, REV = "google/fleurs", "70bb2e84b976b7e960aa89f1c648e09c59f894dd"
INDIC = ["hi", "bn", "gu", "kn", "ml", "mr", "or", "pa", "ta", "te"]

ADV = [
    ("hi", "मेरा फ़ोन नंबर 9876543210 है और पिन 482913 है।"),
    ("hi", "कल 15 अगस्त 2025 को सुबह 7:30 बजे ट्रेन है।"),
    ("hi", "इसकी कीमत ₹1,250.50 है, यानी 12% ज़्यादा।"),
    ("hi", "मैंने Google Maps पर रास्ता देखा, पर GPS बंद था।"),
    ("hi", "पेड़ पर बैठी चिड़िया ज़ोर से गा रही थी।"),
    ("hi", "छाेटा बच्चा काॅफी नहीं पीता।"),
    ("hi", "आज का तापमान 32°C है और हवा 15 km/h चल रही है।"),
    ("en", "Your OTP is 482913, valid for 10 minutes."),
    ("en", "The meeting is on 12/03/2025 at 3:45 PM in room 204."),
    ("en", "It costs \x2419.99, or about ₹1,650 after 18% GST."),
    ("en", "Visit https://example.com/help or email support\x40example.com."),
    ("en", "Dr. Smith's flight AI-302 lands at 06:10; call +91 98765 43210."),
    ("en", "I can't believe it's already 2026 - we've got 3.5 weeks left!"),
    ("en", "NASA and ISRO launched the CHANDRAYAAN mission [laughs] yesterday."),
    ("en", "He read the book, then he'll read another; they live live."),
    ("mr", "माझा नंबर 9876543210 आहे."),
    ("bn", "আজ ১৫ তারিখ, দাম ২৫০ টাকা।"),
    ("ta", "இன்று 15 ஆம் தேதி, விலை ₹250."),
    ("te", "నా ఫోన్ నంబర్ 9876543210."),
    ("or", "ଆଜି ୱାଶିଂଟନରେ ବର୍ଷା ହେଲା।"),
]


def fetch(name, cache):
    os.makedirs(cache, exist_ok=True)
    path = os.path.join(cache, name.replace("/", "__"))
    if not os.path.exists(path):
        url = f"https://huggingface.co/datasets/{REPO}/resolve/{REV}/{name}"
        with urllib.request.urlopen(url) as src:
            data = src.read()
        open(path + ".part", "wb").write(data)
        os.replace(path + ".part", path)
    return path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--board", default="reference/fixtures")
    ap.add_argument("--out", required=True)
    ap.add_argument("--cache", default="work/mp/cache/fleurs")
    ap.add_argument("--n-open", type=int, default=2000)
    ap.add_argument("--n-indic", type=int, default=300)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    w = lambda name, rows: open(os.path.join(a.out, name + ".jsonl"), "w", encoding="utf-8").write(
        "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))
    rows = []
    for fx in ("quality-en-v1", "quality-en", "tuning-en", "load-en"):
        for line in open(os.path.join(a.board, fx + ".jsonl"), encoding="utf-8"):
            r = json.loads(line)
            rows.append({"id": r["id"], "text": r["text"], "lang": "en"})
    w("en-board", rows)
    rows = []
    for k, line in enumerate(open(os.path.join(a.board, "open-en.jsonl"), encoding="utf-8")):
        if k >= a.n_open:
            break
        r = json.loads(line)
        rows.append({"id": r.get("id", f"open-{k}"), "text": r["text"], "lang": "en"})
    w("en-open", rows)
    for lang in INDIC:
        p = fetch(f"data/{lang}_in/test.tsv", a.cache)
        rows, seen = [], set()
        for fields in csv.reader(open(p, encoding="utf-8").read().splitlines(), delimiter="\t", quoting=csv.QUOTE_NONE):
            if len(fields) != 7 or fields[2] in seen:
                continue
            seen.add(fields[2])
            rows.append({"id": f"fleurs-{lang}-{fields[0]}", "text": fields[2], "lang": lang})
            if len(rows) >= a.n_indic:
                break
        w(f"fleurs-{lang}", rows)
    w("adv", [{"id": f"adv-{k:02d}", "text": t, "lang": l} for k, (l, t) in enumerate(ADV)])
    print(sorted(os.listdir(a.out)))


if __name__ == "__main__":
    main()
