"""Interleaved fresh-process rounds in Williams order, then paired-round ratio CIs (inferencekit bench-rounds rule).

  python3 rounds.py run --bench bench_conv.py --arms vck,cudnn_fma,kt2n --rounds 6 --out runs/x3 -- --shapes kokoro --B 1,4
  python3 rounds.py analyze --out runs/x3 --base cudnn_fma --cand vck

Each (round, arm) is a fresh python process (new CUDA context, new cudnnFind). The round statistic is the
in-process median; the comparison statistic is the per-round paired ratio time(base)/time(cand) (> 1 means
cand is faster), with a bootstrap CI95 over rounds. A "win" needs the whole CI95 above 1.02.
"""
import argparse
import json
import os
import random
import statistics
import subprocess
import sys
import time


# Per-arm process environment (only for arms whose definition is an env setting).
ARM_ENV = {"ggml_fp32": {"NVIDIA_TF32_OVERRIDE": "0"}}
# More arm environments from the caller, e.g. ROUNDS_ARM_ENV='{"vck_base": {"VCK_LIB": "/path/libvck.so"}}' to A/B
# two builds of the same kernel library (bench_conv.py treats every "vck_<tag>" arm as vck, labelled vck_<tag>).
ARM_ENV.update(json.loads(os.environ.get("ROUNDS_ARM_ENV", "{}")))


def williams(n):
    """Williams Latin square rows for n treatments (n even: n rows; n odd: 2n rows)."""
    base = [0]
    lo, hi = 1, n - 1
    take_lo = True
    while len(base) < n:
        if take_lo:
            base.append(lo); lo += 1
        else:
            base.append(hi); hi -= 1
        take_lo = not take_lo
    rows = [[(x + r) % n for x in base] for r in range(n)]
    if n % 2:
        rows += [list(reversed(r)) for r in rows]
    return rows


def run(a, extra):
    arms = a.arms.split(",")
    sq = williams(len(arms))
    os.makedirs(a.out, exist_ok=True)
    log = open(os.path.join(a.out, "schedule.jsonl"), "a")
    for r in range(a.rounds):
        order = [arms[i] for i in sq[r % len(sq)]]
        for arm in order:
            t0 = time.time()
            path = os.path.join(a.out, f"r{r:02d}_{arm}.jsonl")
            cmd = [sys.executable, a.bench, "--arm", arm, "--round", str(r)] + extra
            env = dict(os.environ, **ARM_ENV.get(arm, {}))
            with open(path, "w") as f:
                p = subprocess.run(cmd, stdout=f, stderr=subprocess.PIPE, text=True, env=env)
            log.write(json.dumps({"round": r, "arm": arm, "rc": p.returncode, "s": round(time.time() - t0, 1),
                                  "stderr_tail": p.stderr[-400:]}) + "\n")
            log.flush()
            print(f"round {r} arm {arm} rc={p.returncode} {time.time() - t0:.0f}s", flush=True)


def load(out):
    recs = []
    for fn in sorted(os.listdir(out)):
        if fn.startswith("r") and fn.endswith(".jsonl"):
            for line in open(os.path.join(out, fn)):
                line = line.strip()
                if line.startswith("{"):
                    recs.append(json.loads(line))
    return recs


def boot_ci(vals, n=4000, seed=1):
    rng = random.Random(seed)
    k = len(vals)
    meds = []
    for _ in range(n):
        s = [vals[rng.randrange(k)] for _ in range(k)]
        meds.append(statistics.median(s))
    meds.sort()
    return meds[int(0.025 * n)], meds[int(0.975 * n) - 1]


def add_best_of(recs, name):
    """name = 'best:armA+armB': add synthetic records (arm=name) holding, per (shape, B, round), the fastest of the
    listed arms that ran OK in that round (a tuned framework picking the best library per layer)."""
    if not name or not name.startswith("best:"):
        return recs
    arms = set(name[5:].split("+"))
    best = {}
    for r in recs:
        if r["arm"] in arms and r.get("status") == "OK":
            k = (r["shape"], r["B"], r["round"])
            if k not in best or r["us_median"] < best[k]["us_median"]:
                best[k] = r
    return recs + [dict(r, arm=name, best_arm=r["arm"]) for r in best.values()]


def analyze(a):
    recs = add_best_of([r for r in load(a.out) if r.get("status") == "OK"], a.base)
    key = lambda r: (r["shape"], r["B"])
    by = {}
    for r in recs:
        by.setdefault(key(r), {}).setdefault(r["arm"], {})[r["round"]] = r
    rows = []
    for k in sorted(by):
        d = by[k]
        if a.base not in d or a.cand not in d:
            continue
        rounds = sorted(set(d[a.base]) & set(d[a.cand]))
        if not rounds:
            continue
        ratios = [d[a.base][r]["us_median"] / d[a.cand][r]["us_median"] for r in rounds]
        lo, hi = boot_ci(ratios) if len(ratios) >= 3 else (min(ratios), max(ratios))
        med = statistics.median(ratios)
        verdict = "WIN" if lo > 1.02 else ("LOSS" if hi < 0.98 else "TIE/UNPROVEN")
        cb = statistics.median(d[a.base][r]["us_median"] for r in rounds)
        cc = statistics.median(d[a.cand][r]["us_median"] for r in rounds)
        row = {"shape": k[0], "B": k[1], "rounds": len(rounds), "base_us": round(cb, 2), "cand_us": round(cc, 2),
               "ratio_base_over_cand": round(med, 4), "ci95": [round(lo, 4), round(hi, 4)], "verdict": verdict,
               "cand_tflops": round(statistics.median(d[a.cand][r].get("tflops", 0) for r in rounds), 3),
               "base_tflops": round(statistics.median(d[a.base][r].get("tflops", 0) for r in rounds), 3),
               "kill_rule_fires": med < 0.5}
        rows.append(row)
    out = os.path.join(a.out, f"analysis_{a.base.replace(':', '_').replace('+', '_')}_vs_{a.cand}.json")
    json.dump(rows, open(out, "w"), indent=1)
    for r in rows:
        print(f"{r['shape']:28s} B={r['B']:<3d} base {r['base_us']:>10.1f}us cand {r['cand_us']:>10.1f}us "
              f"ratio {r['ratio_base_over_cand']:.3f} [{r['ci95'][0]:.3f},{r['ci95'][1]:.3f}] {r['verdict']}"
              f"  cand {r['cand_tflops']:.2f} TF/s  base {r['base_tflops']:.2f} TF/s")
    print("wrote", out)


def main():
    argv = sys.argv[1:]
    extra = []
    if "--" in argv:
        i = argv.index("--")
        argv, extra = argv[:i], argv[i + 1:]
    ap = argparse.ArgumentParser()
    ap.add_argument("op", choices=["run", "analyze"])
    ap.add_argument("--bench")
    ap.add_argument("--arms")
    ap.add_argument("--rounds", type=int, default=4)
    ap.add_argument("--out", required=True)
    ap.add_argument("--base")
    ap.add_argument("--cand")
    a = ap.parse_args(argv)
    if a.op == "run":
        run(a, extra)
    else:
        analyze(a)


if __name__ == "__main__":
    main()
