#!/usr/bin/env python3
"""Paired-round ratios for a lab.py run, with the board's own statistics (reporting/statistics.py).

  python analyze.py <lab_dir> --reference ARM --candidate ARM [--board reference]

Ratios: above one favours the candidate. Latency = median(ref per-round p50)/median(cand per-round p50);
throughput = median(cand)/median(ref). CI: paired percentile bootstrap over rounds, 2000 resamples,
seed 42; "improved" needs the whole CI95 above 1.02.
"""
import argparse
import json
import sys
from pathlib import Path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("lab", type=Path)
    ap.add_argument("--reference", required=True)
    ap.add_argument("--candidate", required=True)
    ap.add_argument("--board", default="reference")
    a = ap.parse_args()
    sys.path.insert(0, a.board)
    from reporting.statistics import paired_ratio
    lab = json.loads((a.lab / "lab.json").read_text())
    per = {}
    for c in lab["cells"]:
        per.setdefault(c["arm"], {})[c["round"]] = c
    ref, cand = per[a.reference], per[a.candidate]
    rounds = sorted(set(ref) & set(cand))
    out = {"reference": a.reference, "candidate": a.candidate, "rounds": rounds, "metrics": {}}
    levels = sorted({k for c in lab["cells"] if c["arm"] in (a.reference, a.candidate) for k in c["levels"]},
                    key=lambda s: int(s[1:]))
    for lv in levels:
        if not all(lv in ref[i]["levels"] and lv in cand[i]["levels"] for i in rounds):
            continue
        for metric, direction in (("p50_ms", "lower"), ("p95_ms", "lower"), ("throughput_rps", "higher")):
            r = {i: ref[i]["levels"][lv][metric] for i in rounds if lv in ref[i]["levels"]}
            c = {i: cand[i]["levels"][lv][metric] for i in rounds if lv in cand[i]["levels"]}
            eligible = all(ref[i]["levels"][lv]["complete"] == ref[i]["levels"][lv]["planned"] and
                           cand[i]["levels"][lv]["complete"] == cand[i]["levels"][lv]["planned"] for i in r)
            res = paired_ratio(r, c, eligible=eligible, direction=direction)
            res["reference_per_round"] = [r[i] for i in sorted(r)]
            res["candidate_per_round"] = [c[i] for i in sorted(c)]
            out["metrics"][f"{lv}.{metric}"] = res
        wer_r = {ref[i]["levels"][lv]["corpus_wer"] for i in rounds}
        wer_c = {cand[i]["levels"][lv]["corpus_wer"] for i in rounds}
        out["metrics"][f"{lv}.corpus_wer"] = {"reference": sorted(wer_r), "candidate": sorted(wer_c)}
    # Transcript identity per clip under the timed regime (gate E evidence): hypothesis hashes of every
    # candidate request vs the reference arm's hash for the same clip (reference must agree with itself).
    def hashes(arm_cells, lv):
        out = {}
        for i in rounds:
            d = a.lab / f"r{i:02d}-{arm_cells[i]['arm']}" / f"closed-{lv}" / "requests.jsonl"
            if d.exists():
                for line in d.read_text().splitlines():
                    r = json.loads(line)
                    out.setdefault(r["id"], set()).add(r.get("hypothesis_sha256"))
        return out
    ident = {}
    for lv in levels:
        hr, hc = hashes(ref, lv), hashes(cand, lv)
        if hr and hc:
            common = sorted(set(hr) & set(hc))
            ident[lv] = {"clips": len(common), "reference_self_consistent": sum(len(hr[k]) == 1 for k in common),
                         "candidate_self_consistent": sum(len(hc[k]) == 1 for k in common),
                         "identical_to_reference": sum(hr[k] == hc[k] and len(hr[k]) == 1 for k in common)}
    out["transcript_identity"] = ident
    mem = lambda arm: [arm[i].get("memory_mib", {}).get("end", {}).get("VmHWM") for i in rounds]
    out["vmhwm_mib"] = {"reference": mem(ref), "candidate": mem(cand)}
    out["launch_to_ready_s"] = {"reference": [ref[i]["launch_to_ready_s"] for i in rounds],
                                "candidate": [cand[i]["launch_to_ready_s"] for i in rounds]}
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
