"""Summarise run_cell outputs: per arm/round/level throughput, completion p50/p95, RTF p50, peak RSS."""
import json, sys
from pathlib import Path
root = Path(sys.argv[1])
rows = []
for cell in sorted(root.glob("**/r[0-9][0-9]-*")):
    if not cell.is_dir():
        continue
    life = cell / "lifecycle.json"
    status = json.loads(life.read_text()).get("status") if life.exists() else "?"
    mem = cell / "memory.summary.json"
    rss = json.loads(mem.read_text()).get("sampled_peak_rss_bytes", 0) / 2**20 if mem.exists() else None
    for lvl in sorted(cell.glob("closed-c*"), key=lambda p: int(p.name[8:])):
        if not (lvl / "summary.json").exists():
            continue
        s = json.loads((lvl / "summary.json").read_text())
        m = s.get("metrics", {})
        rows.append({"cell": str(cell.relative_to(root)), "level": lvl.name, "n": s["complete_requests"],
                     "rps": round(s["throughput_rps"], 4), "p50_ms": round(m.get("complete_ms", {}).get("p50", 0)),
                     "p95_ms": round(m.get("complete_ms", {}).get("p95", 0)), "rtf_p50": round(m.get("rtf", {}).get("p50", 0), 3),
                     "status": status, "peak_rss_mib": round(rss) if rss else None})
for r in rows:
    print(json.dumps(r))
