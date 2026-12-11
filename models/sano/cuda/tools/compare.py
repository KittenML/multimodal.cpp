#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only (Multimodal.cpp GPL build; Sano plugin)
"""Compare two render directories (<id>.ids/.dur/.pcm16): token ids, durations,
PCM16 exact-match fraction, +-1 LSB fraction, max |diff|, and SNR (dB) of B vs A.
Usage: compare.py A_DIR B_DIR [--ids-list file] [--json out.json]"""
import argparse
import json
from pathlib import Path

import numpy as np


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("a")
    p.add_argument("b")
    p.add_argument("--json")
    p.add_argument("--label", default="")
    a = p.parse_args()
    A, B = Path(a.a), Path(b := a.b)
    rows = []
    for fa in sorted(A.glob("*.pcm16")):
        fid = fa.stem
        fb = B / f"{fid}.pcm16"
        if not fb.exists():
            continue
        r = {"id": fid}
        for ext in ("ids", "dur"):
            ta, tb = A / f"{fid}.{ext}", B / f"{fid}.{ext}"
            if ta.exists() and tb.exists():
                r[ext + "_equal"] = ta.read_text().split() == tb.read_text().split()
        xa = np.fromfile(fa, dtype="<i2").astype(np.int64)
        xb = np.fromfile(fb, dtype="<i2").astype(np.int64)
        r["samples_a"], r["samples_b"] = int(xa.size), int(xb.size)
        if xa.size == xb.size:
            d = np.abs(xa - xb)
            r["exact_frac"] = float(np.mean(d == 0))
            r["within1_frac"] = float(np.mean(d <= 1))
            r["max_abs"] = int(d.max())
            sig = float(np.sum(xa.astype(np.float64) ** 2))
            err = float(np.sum((xa - xb).astype(np.float64) ** 2))
            r["snr_db"] = float("inf") if err == 0 else 10 * np.log10(sig / err)
            r["byte_identical"] = bool(np.array_equal(xa, xb))
        rows.append(r)
    same = [r for r in rows if "exact_frac" in r]
    summary = {
        "label": a.label, "a": str(A), "b": str(B), "compared": len(rows), "same_length": len(same),
        "ids_equal": sum(1 for r in rows if r.get("ids_equal")),
        "dur_equal": sum(1 for r in rows if r.get("dur_equal")),
        "byte_identical": sum(1 for r in same if r["byte_identical"]),
        "exact_frac_mean": float(np.mean([r["exact_frac"] for r in same])) if same else None,
        "exact_frac_min": float(np.min([r["exact_frac"] for r in same])) if same else None,
        "within1_frac_min": float(np.min([r["within1_frac"] for r in same])) if same else None,
        "max_abs_max": int(max(r["max_abs"] for r in same)) if same else None,
        "snr_db_min": float(min(r["snr_db"] for r in same)) if same else None,
    }
    print(json.dumps(summary))
    if a.json:
        Path(a.json).write_text(json.dumps({"summary": summary, "rows": rows}, indent=1) + "\n")


if __name__ == "__main__":
    main()
