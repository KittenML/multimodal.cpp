"""Parity of the native Mithi CUDA engine vs the reference goldens (tools/convert_pack.py --golden-*).

usage: python parity.py --golden DIR --run DIR [--json out.json]
  DIR/index.json + <name>.npz from the unmodified reference (codes, dec_ids, n_draws, audio per piece);
  run DIR = mithi_cuda_cli run --out: codes.jsonl (per fixture: dec_ids + P5 codes per piece) and <id>.pcm.
Reports per piece: writer code identity (dec_ids + all 12 P5/breath columns), first divergent token, and for
single-piece fixtures the PCM16 SNR / max |diff| vs the reference audio converted exactly like the board
(clip, rint(x * 32768)).
"""
import argparse
import json
import os

import numpy as np


def pcm16(x):
    return np.clip(np.rint(np.clip(x, -1.0, 1.0).astype(np.float64) * 32768.0), -32768, 32767).astype(np.int16)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--golden", required=True)
    ap.add_argument("--run", required=True)
    ap.add_argument("--json")
    a = ap.parse_args()
    idx = json.load(open(os.path.join(a.golden, "index.json")))
    by_fx = {}
    for e in idx:
        by_fx.setdefault(e["fixture"], []).append(e)
    runs = {}
    for line in open(os.path.join(a.run, "codes.jsonl")):
        r = json.loads(line)
        runs[r["id"]] = r
    rows, n_same, n_pieces, pcm_rows = [], 0, 0, []
    for fid, pieces in by_fx.items():
        if fid not in runs:
            continue
        r = runs[fid]
        for e in sorted(pieces, key=lambda x: x["piece"]):
            g = np.load(os.path.join(a.golden, e["name"] + ".npz"))
            gc, gi = g["codes"].astype(np.int64), g["dec_ids"].astype(np.int64)
            pi = e["piece"]
            if pi >= len(r["codes"]):
                rows.append({"name": e["name"], "error": "missing piece"})
                continue
            oc, oi = np.array(r["codes"][pi], dtype=np.int64), np.array(r["dec_ids"][pi], dtype=np.int64)
            same = oc.shape == gc.shape and oi.shape == gi.shape and (oc == gc).all() and (oi == gi).all()
            first = None
            if not same:
                n = min(len(oc), len(gc))
                diff = [t for t in range(n) if not (oc[t] == gc[t]).all() or oi[t] != gi[t]]
                first = diff[0] if diff else n
            n_pieces += 1
            n_same += int(same)
            rows.append({"name": e["name"], "same": bool(same), "first_div": first, "n_ref": int(len(gc)),
                         "n_ours": int(len(oc))})
        if len(pieces) == 1 and os.path.exists(os.path.join(a.run, fid + ".pcm")):
            ours = np.fromfile(os.path.join(a.run, fid + ".pcm"), dtype=np.int16).astype(np.float64)
            ref = pcm16(np.load(os.path.join(a.golden, pieces[0]["name"] + ".npz"))["audio"]).astype(np.float64)
            if len(ours) == len(ref):
                d = ours - ref
                snr = 10 * np.log10((ref ** 2).sum() / max((d ** 2).sum(), 1e-9))
                pcm_rows.append({"fixture": fid, "len": len(ref), "identical": bool((d == 0).all()),
                                 "max_lsb": int(np.abs(d).max()), "snr_db": round(float(snr), 2)})
            else:
                pcm_rows.append({"fixture": fid, "len_ours": len(ours), "len_ref": len(ref)})
    out = {"pieces": n_pieces, "codes_identical": n_same, "rows": rows, "pcm": pcm_rows,
           "pcm_len_match": sum(1 for p in pcm_rows if "len" in p),
           "pcm_min_snr_db": min((p["snr_db"] for p in pcm_rows if "snr_db" in p), default=None),
           "pcm_max_lsb": max((p["max_lsb"] for p in pcm_rows if "max_lsb" in p), default=None)}
    print(json.dumps({k: v for k, v in out.items() if k not in ("rows", "pcm")}))
    for r in rows:
        if not r.get("same"):
            print(json.dumps(r))
    if a.json:
        json.dump(out, open(a.json, "w"), indent=1)


if __name__ == "__main__":
    main()
