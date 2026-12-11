"""Per-model conv-stack aggregates from X3 rounds: sum of per-shape medians over the model's real layer list,
per round and arm; paired-round ratio base/cand with bootstrap CI95 (rounds.boot_ci). Derived numbers.

Layer lists (counts per shape name in bench_conv.shapes):
  kokoro/mithi generator: 3 resblocks per stage (K=3,7,11), each = convs1 (K, d) d in 1,3,5 + convs2 (K, 1) x3,
      plus noise_res AdaINResBlock1 (K=7 at stage 1, K=11 at stage 2), 2 polyphase ConvT, conv_post.
  turbo HiFT: 3 resblocks per stage (K=3,7,11) x 3 stages, same dilation pattern, 3 ConvT.
  sano decoder: pre, up0..2, 3 banks x 3 branches (conv1 (K,d1) + conv2 (K,d2)), post.
"""
import json
import os
import statistics
import sys

from rounds import add_best_of, boot_ci, load


def kokoro_layers():
    L = {}
    for st in ("s1", "s2"):
        for K in (3, 7, 11):
            L[f"kok_{st}_k{K}_d1"] = L.get(f"kok_{st}_k{K}_d1", 0) + 4
            L[f"kok_{st}_k{K}_d3"] = L.get(f"kok_{st}_k{K}_d3", 0) + 1
            L[f"kok_{st}_k{K}_d5"] = L.get(f"kok_{st}_k{K}_d5", 0) + 1
        nK = 7 if st == "s1" else 11  # noise_res
        L[f"kok_{st}_k{nK}_d1"] += 4
        L[f"kok_{st}_k{nK}_d3"] += 1
        L[f"kok_{st}_k{nK}_d5"] += 1
    L["kok_up1_ct20s10"] = 1
    L["kok_up2_ct12s6"] = 1
    L["kok_post_k7"] = 1
    return L


def turbo_layers():
    L = {}
    for st in ("s1", "s2", "s3"):
        for K in (3, 7, 11):
            L[f"hift_{st}_k{K}_d1"] = 4
            L[f"hift_{st}_k{K}_d3"] = 1
            L[f"hift_{st}_k{K}_d5"] = 1
    L.update({"hift_up1_ct16s8": 1, "hift_up2_ct11s5": 1, "hift_up3_ct7s3": 1})
    return L


def sano_layers():
    L = {"sano_pre_k7": 1, "sano_up0_ct16s8": 1, "sano_up1_ct16s8": 1, "sano_up2_ct8s4": 1, "sano_post_k7": 1}
    for st in ("res0", "res1", "res2"):
        for (K, d) in [(3, 1), (3, 2), (5, 2), (5, 6), (7, 3), (7, 12)]:
            L[f"sano_{st}_k{K}_d{d}"] = 1
    return L


MODELS = {"kokoro_generator": kokoro_layers(), "turbo_hift": turbo_layers(), "sano_decoder": sano_layers()}


def main():
    out, base, cand = sys.argv[1], sys.argv[2], sys.argv[3]
    partial = len(sys.argv) > 4 and sys.argv[4] == "partial"  # drop layers either arm did not run; listed in output
    recs = add_best_of([r for r in load(out) if r.get("status") == "OK"], base)  # base may be best:armA+armB
    idx = {}
    for r in recs:
        idx[(r["shape"], r["B"], r["arm"], r["round"])] = r["us_median"]
    Bs = sorted({r["B"] for r in recs})
    rounds = sorted({r["round"] for r in recs})
    res = []
    for model, L in MODELS.items():
        for B in Bs:
            ratios, tb, tc, missing = [], [], [], set()
            if partial:
                L = {k: v for k, v in L.items()
                     if all((k, B, a, rd) in idx for a in (base, cand) for rd in rounds)}
                missing = set(MODELS[model]) - set(L)
            for rd in rounds:
                sb = sc = 0.0
                ok = True
                for shp, cnt in L.items():
                    kb, kc = (shp, B, base, rd), (shp, B, cand, rd)
                    if kb not in idx or kc not in idx:
                        ok = False
                        missing.add(shp)
                        continue
                    sb += cnt * idx[kb]
                    sc += cnt * idx[kc]
                if ok:
                    ratios.append(sb / sc); tb.append(sb); tc.append(sc)
            if not ratios:
                res.append({"model": model, "B": B, "status": "INCOMPLETE", "missing": sorted(missing)})
                continue
            lo, hi = boot_ci(ratios) if len(ratios) >= 3 else (min(ratios), max(ratios))
            res.append({"model": model, "B": B, "rounds": len(ratios), "base": base, "cand": cand,
                        "base_ms": round(statistics.median(tb) / 1000, 3), "cand_ms": round(statistics.median(tc) / 1000, 3),
                        "ratio_base_over_cand": round(statistics.median(ratios), 4), "ci95": [round(lo, 4), round(hi, 4)],
                        "verdict": "WIN" if lo > 1.02 else ("LOSS" if hi < 0.98 else "TIE/UNPROVEN"),
                        "layers": sum(L.values()), "excluded": sorted(missing) if partial else []})
    tag = base.replace(":", "_").replace("+", "_")
    path = os.path.join(out, f"aggregate_{tag}_vs_{cand}{'_partial' if partial else ''}.json")
    json.dump(res, open(path, "w"), indent=1)
    for r in res:
        print(json.dumps(r))


if __name__ == "__main__":
    main()
