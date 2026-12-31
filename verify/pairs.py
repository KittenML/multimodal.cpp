#!/usr/bin/env python3
"""Is a new version slower? Runs the same `multimodal run` with two installed programs in turn. See verify/README.md.

  python3 verify/pairs.py old/bin/multimodal new/bin/multimodal whisper-turbo hello.wav --device cuda:0
  python3 verify/pairs.py --pairs 20 OLD NEW kokoro "Hello" -o hello.wav

Standard library only. Exit status 1 when a run fails; a failed run is timed like the others.
"""
import argparse, json, statistics, subprocess, sys, time
from pathlib import Path


def once(program, arguments):
    """One run, which loads the model itself (--verbose), never through a server that is already running."""
    start = time.monotonic()
    done = subprocess.run([program, "run", *arguments, "--json", "--verbose"], capture_output=True,
                          stdin=subprocess.DEVNULL, encoding="utf-8", errors="replace")
    wall = time.monotonic() - start
    if done.returncode:
        errors = [line for line in done.stderr.splitlines() if line.startswith("error")] or [f"exit {done.returncode}"]
        return {"wall": wall, "error": errors[0]}
    report = json.loads(done.stdout.strip().splitlines()[-1])
    load = report["timings"].get("load", 0)
    made = Path(report["output_path"]).read_bytes() if report.get("output_path") else report.get("text")
    return {"wall": wall, "load": load, "rest": wall - load, "made": made}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--pairs", type=int, default=10)
    parser.add_argument("old", help="the program of the old version")
    parser.add_argument("new", help="the program of the new version")
    parser.add_argument("arguments", nargs=argparse.REMAINDER, help="what follows `multimodal run`")
    args = parser.parse_args()
    if args.pairs < 1 or not args.arguments:
        parser.error("give at least one pair and a model")
    runs = {"old": [], "new": []}
    for n in range(args.pairs + 1):
        for name in ("old", "new") if n % 2 else ("new", "old"):
            run = once(getattr(args, name), args.arguments)
            if n:  # the first pair only fills the file cache
                runs[name].append(run)
                print(f"{n:3} {name} {run['wall']:.3f} s {run.get('error', '')}", flush=True)
    print(f"\n| seconds, median of {args.pairs} | old | new | new - old |\n|---|---:|---:|---:|")
    for part, label in (("wall", "whole command"), ("load", "loading the model"), ("rest", "everything else")):
        old, new = ([run[part] for run in runs[name] if part in run] for name in ("old", "new"))
        if old and new:
            old, new = statistics.median(old), statistics.median(new)
            print(f"| {label} | {old:.3f} | {new:.3f} | {new - old:+.3f} |")
    slower = sum(new["wall"] > old["wall"] for old, new in zip(runs["old"], runs["new"]))
    failed = {name: sum("error" in run for run in runs[name]) for name in runs}
    print(f"\nnew is slower in {slower} of {args.pairs} pairs")
    if any(failed.values()):
        print(f"FAILED runs: old {failed['old']}, new {failed['new']}")
        return 1
    first = runs["old"][0]["made"]
    same = all(run["made"] == first for run in runs["old"] + runs["new"])
    print("every output is the same" if same else "outputs differ: listen or look before you compare the times")
    return 0


if __name__ == "__main__":
    sys.exit(main())
