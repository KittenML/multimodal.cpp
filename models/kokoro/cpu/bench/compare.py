"""Paired-round comparison for a multi-round run_cell output: per level, per-round throughput of each arm, the
per-round ratio candidate/competitor, its median and a paired bootstrap CI95 (rounds resampled), plus pooled
completion p50/p95 and peak RSS. Claim rule (plan 2.1.5): whole CI95 of the speed ratio above 1.02."""
import argparse, json, random, statistics
from pathlib import Path


def pct(xs, q):
    xs = sorted(xs)
    if not xs:
        return None
    k = (len(xs) - 1) * q
    f = int(k)
    return xs[f] + (xs[min(f + 1, len(xs) - 1)] - xs[f]) * (k - f)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run")
    ap.add_argument("--candidate", required=True)
    ap.add_argument("--competitors", required=True)
    ap.add_argument("--boot", type=int, default=5000)
    a = ap.parse_args()
    root = Path(a.run)
    data = {}  # (arm, level) -> {round: rps}; lat pooled
    lat, rss = {}, {}
    for cell in sorted(root.glob("r[0-9][0-9]-*")):
        rnd, arm = int(cell.name[1:3]), cell.name[4:]
        m = cell / "memory.summary.json"
        if m.exists():
            rss.setdefault(arm, []).append(json.loads(m.read_text()).get("sampled_peak_rss_bytes", 0) / 2**20)
        for lvl in cell.glob("closed-c*"):
            s = json.loads((lvl / "summary.json").read_text())
            data.setdefault((arm, lvl.name), {})[rnd] = s["throughput_rps"]
            recs = lvl / "requests.jsonl"
            if recs.exists():
                for line in recs.open():
                    r = json.loads(line)
                    if r.get("outcome") == "complete":
                        lat.setdefault((arm, lvl.name), []).append(r["metrics"]["complete_ms"])
    levels = sorted({l for _, l in data}, key=lambda x: int(x[8:]))
    out = {"run": str(root), "levels": {}}
    rng = random.Random(42)
    for lvl in levels:
        row = {}
        for arm in [a.candidate] + a.competitors.split(","):
            d = data.get((arm, lvl), {})
            L = lat.get((arm, lvl), [])
            row[arm] = {"rounds": len(d), "rps_median": statistics.median(d.values()) if d else None,
                        "rps_by_round": [round(d[k], 4) for k in sorted(d)],
                        "complete_p50_ms": pct(L, .5), "complete_p95_ms": pct(L, .95), "n": len(L),
                        "peak_rss_mib_median": statistics.median(rss[arm]) if rss.get(arm) else None}
        cand = data.get((a.candidate, lvl), {})
        for comp in a.competitors.split(","):
            c = data.get((comp, lvl), {})
            rounds = sorted(set(cand) & set(c))
            if not rounds:
                continue
            ratios = [cand[r] / c[r] for r in rounds]
            boots = sorted(statistics.median([ratios[rng.randrange(len(ratios))] for _ in ratios]) for _ in range(a.boot))
            row[f"ratio_vs_{comp}"] = {"median": statistics.median(ratios), "ci95": [boots[int(.025 * a.boot)], boots[int(.975 * a.boot) - 1]],
                                       "per_round": [round(x, 3) for x in ratios],
                                       "claim_rule_ci_low_gt_1.02": boots[int(.025 * a.boot)] > 1.02}
        out["levels"][lvl] = row
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
