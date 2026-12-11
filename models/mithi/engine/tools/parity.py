#!/usr/bin/env python3
"""Compare a Multimodal.cpp run dir (mithi_cli --trace) with a reference capture (ref_capture.py): writer code identity per
fixture (every piece's dec_ids and codes) and PCM s16le (length, max |diff| in LSB, % identical samples, SNR dB).
usage: parity.py REF_DIR MM_DIR [--json OUT]"""
import json
import math
import os
import sys

import numpy as np


def main():
    ref, vc = sys.argv[1], sys.argv[2]
    out = sys.argv[sys.argv.index("--json") + 1] if "--json" in sys.argv else None
    ids = sorted(f[:-11] for f in os.listdir(ref) if f.endswith(".codes.json"))
    rows, same, n, worst_snr, max_lsb, len_eq = [], 0, 0, 1e9, 0, 0
    for i in ids:
        rp = os.path.join(vc, i + ".codes.json")
        if not os.path.exists(rp):
            continue
        r, v = json.load(open(os.path.join(ref, i + ".codes.json"))), json.load(open(rp))
        ident = r["dec_ids"] == v["dec_ids"] and r["codes"] == v["codes"]
        row = {"id": i, "codes_identical": ident}
        a, b = os.path.join(ref, i + ".pcm"), os.path.join(vc, i + ".pcm")
        if os.path.exists(a) and os.path.exists(b):
            x, y = np.fromfile(a, "<i2").astype(np.int64), np.fromfile(b, "<i2").astype(np.int64)
            row["len_ref"], row["len_vc"] = len(x), len(y)
            if len(x) == len(y):
                len_eq += 1
                d = np.abs(x - y)
                err = float(np.sum((x - y) ** 2))
                sig = float(np.sum(x ** 2))
                snr = 10 * math.log10(sig / err) if err > 0 else float("inf")
                row.update(max_lsb=int(d.max()), identical_pct=round(100 * float(np.mean(d == 0)), 3), snr_db=round(snr, 2))
                worst_snr, max_lsb = min(worst_snr, snr), max(max_lsb, int(d.max()))
        rows.append(row)
        n += 1
        same += ident
    summ = {"fixtures": n, "codes_identical": same, "pcm_len_equal": len_eq, "min_snr_db": round(worst_snr, 2),
            "max_lsb": max_lsb}
    print(json.dumps(summ))
    for r in rows:
        if not r["codes_identical"] or r.get("snr_db", 1e9) < 60:
            print(json.dumps(r))
    if out:
        json.dump({"summary": summ, "rows": rows}, open(out, "w"))


if __name__ == "__main__":
    main()
