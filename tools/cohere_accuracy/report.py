#!/usr/bin/env python3
# Summarise baseline/*.json: per-language error rate table, transcript differences vs official, timings, memory.
import json, sys, glob, os, statistics
sys.path.insert(0, os.path.dirname(os.path.abspath(sys.argv[1])) + "/..")
acc = sys.argv[1]  # accuracy dir
sys.path.insert(0, acc)
import score
man = json.load(open(f"{acc}/manifest.json"))
runs = {}
for f in sorted(glob.glob(f"{acc}/baseline/*.json")):
    n = os.path.basename(f)[:-5]
    if n.endswith(".server") or n in ("scored",): continue
    runs[n] = json.load(open(f))
order = ["official"] + [k for k in sorted(runs) if k != "official"]
tabs = {n: score.score(runs[n]["results"], man)[0] for n, r in runs.items() if "results" in r}
keys = [k for k in tabs["official"] if not k.startswith("_")] + ["_macro_avg_short"]
out = ["| set | metric | " + " | ".join(order) + " |", "|---|---|" + "---|" * len(order)]
for k in keys:
    m = tabs["official"][k].get("metric", "")
    out.append(f"| {k} | {m} | " + " | ".join(f"{tabs[n][k]['rate_pct']:.2f}" if n in tabs else "NOT RUN" for n in order) + " |")
print("\n".join(out))
print()
off = runs["official"]["results"]
print("| run | files with text != official | of |"); print("|---|---|---|")
for n in order:
    if n == "official": continue
    r = runs[n]["results"]; d = [f for f in off if (r.get(f, {}).get("text") or "") != (off[f]["text"] or "")]
    print(f"| {n} | {len(d)} | {len(off)} |")
print()
print("| run | short p50 s | short p95 s | long-en s (205-208 s audio) | long-de s | jfk s | meta |"); print("|---|---|---|---|---|---|---|")
kinds = {f["file"]: f["kind"] for f in man["files"]}
for n in order:
    r = runs[n]["results"]; sh = sorted(v["latency_s"] for f, v in r.items() if kinds[f] == "short" and v.get("latency_s"))
    p = lambda q: sh[min(len(sh) - 1, int(q * len(sh)))]
    g = lambda f: r[f]["latency_s"]
    meta = {k: v for k, v in runs[n]["meta"].items() if k not in ("cmd", "first_text")}
    print(f"| {n} | {statistics.median(sh):.3f} | {p(0.95):.3f} | {g('audio/long/long-en.wav'):.2f} | {g('audio/long/long-de.wav'):.2f} | {g('audio/jfk.wav'):.3f} | {json.dumps(meta)[:400]} |")
