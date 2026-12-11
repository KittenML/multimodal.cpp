"""In-process smoke/screen for the Kyutai step program (engine-timed; never a published number).

python -m models.kyutai.tools.smoke --out DIR --conc 1 --n 4 [--no-graphs] [--wav 4]
Reports per-request first-PCM latency from submit, completion latency, frames, and throughput.
"""
import argparse
import json
import threading
import time
import wave
from pathlib import Path


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--assets", default="assets/kyutai")
    p.add_argument("--fixtures", default="reference/fixtures/load-en.jsonl")
    p.add_argument("--out", required=True)
    p.add_argument("--conc", type=int, nargs="+", default=[1])
    p.add_argument("--n", type=int, default=4, help="requests per concurrency level")
    p.add_argument("--b-max", type=int, default=64)
    p.add_argument("--mimi-tiers", default="1,4,16,64")
    p.add_argument("--no-graphs", action="store_true")
    p.add_argument("--wav", type=int, default=2, help="write this many WAVs per level")
    p.add_argument("--skip", type=int, default=0, help="fixture offset")
    p.add_argument("--prof", action="store_true", help="synchronizing phase timers (screens only)")
    p.add_argument("--overlap-mimi", type=int, default=1)
    p.add_argument("--lead-policy", type=int, default=1)
    a = p.parse_args()
    import torch
    from models.kyutai.mm_kyutai.server import load, FIXED
    from models.kyutai.mm_kyutai.engine import KyutaiEngine
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    tts, cond, _ = load(Path(a.assets), "cuda", "bfloat16")
    eng = KyutaiEngine(tts, cond, b_max=a.b_max, mimi_tiers=[int(x) for x in a.mimi_tiers.split(",")],
                       use_graphs=not a.no_graphs, overlap_mimi=bool(a.overlap_mimi),
                       lead_policy=bool(a.lead_policy))
    eng.capture()
    print(f"ready {time.perf_counter() - t0:.1f}s  mem_alloc={torch.cuda.memory_allocated() / 1e9:.2f}GB "
          f"reserved={torch.cuda.memory_reserved() / 1e9:.2f}GB", flush=True)
    th = threading.Thread(target=eng.loop, daemon=True)
    th.start()
    texts = [json.loads(l)["text"] for l in open(a.fixtures)]
    report = {}
    cursor = a.skip
    for conc in a.conc:
        n = max(a.n, conc)
        level_texts = texts[cursor:cursor + n]
        cursor += n
        results = [None] * n
        sem = threading.Semaphore(conc)
        done_all = threading.Event()
        remaining = [n]
        lock = threading.Lock()

        def run(i, text):
            with sem:
                ev = threading.Event()
                rec = {"i": i, "t_sub": time.perf_counter(), "first": None, "chunks": []}

                def sink(kind, payload):
                    if kind == "audio":
                        if rec["first"] is None:
                            rec["first"] = time.perf_counter()
                        rec["chunks"].append(payload)
                    else:
                        rec["end"] = time.perf_counter()
                        rec["kind"] = kind
                        ev.set()
                entries = tts.prepare_script([text], padding_between=FIXED["padding_between"])
                rec["t_sub"] = time.perf_counter()
                eng.submit(entries, sink)
                ev.wait()
                results[i] = rec
            with lock:
                remaining[0] -= 1
                if remaining[0] == 0:
                    done_all.set()
        t_start = time.perf_counter()
        eng.stats.clear()
        if a.prof:
            eng.prof = {}
        threads = [threading.Thread(target=run, args=(i, t)) for i, t in enumerate(level_texts)]
        for t in threads:
            t.start()
        done_all.wait()
        wall = time.perf_counter() - t_start
        ttfa = sorted(1e3 * (r["first"] - r["t_sub"]) for r in results if r["first"])
        comp = sorted(1e3 * (r["end"] - r["t_sub"]) for r in results)
        frames = [sum(len(c) for c in r["chunks"]) // 2 for r in results]
        kinds = [r["kind"] for r in results]

        def pct(xs, q):
            return xs[min(len(xs) - 1, int(q * (len(xs) - 1) + 0.5))] if xs else None
        level = {"conc": conc, "n": n, "wall_s": wall, "rps": n / wall, "ttfa_p50": pct(ttfa, .5),
                 "ttfa_p95": pct(ttfa, .95), "comp_p50": pct(comp, .5), "comp_p95": pct(comp, .95),
                 "audio_s_mean": sum(frames) / len(frames) / 24000, "kinds": sorted(set(kinds)),
                 "rtf_mean": (sum(comp) / len(comp) / 1e3) / (sum(frames) / len(frames) / 24000),
                 "stats": dict(eng.stats),
                 "prof_ms_per_step": {k: (round(1e3 * v / max(1, eng.stats['steps']), 3) if isinstance(v, float) else v)
                                      for k, v in (eng.prof or {}).items()}}
        report[str(conc)] = level
        print(json.dumps({k: (round(v, 3) if isinstance(v, float) else v) for k, v in level.items()}), flush=True)
        for r in results[:a.wav]:
            with wave.open(str(out / f"c{conc}-{r['i']:03d}.wav"), "wb") as w:
                w.setnchannels(1)
                w.setsampwidth(2)
                w.setframerate(24000)
                w.writeframes(b"".join(r["chunks"]))
    (out / "smoke.json").write_text(json.dumps(report, indent=1))
    eng.stop()


if __name__ == "__main__":
    main()
