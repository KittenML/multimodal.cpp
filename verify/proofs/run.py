#!/usr/bin/env python3
"""Prove the bounds checks of the WAV upload decoder with CBMC, then show that the proofs catch seeded bugs.

    python3 verify/proofs/run.py            # every proof, then every seeded bug (each must be caught)
    python3 verify/proofs/run.py --list     # names only

Needs CBMC 6 (CI pins the version in .github/workflows/builds.yml). What each proof says and assumes: verify/README.md.
"""
import argparse
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
INCLUDE = HERE.parents[1] / "core" / "include"

SAMPLES = ["prove_sample_" + kind for kind in ("pcm8", "pcm16", "pcm24", "pcm32", "float32")]
PROOFS = {"wav.c": ["prove_scan", *SAMPLES]}

# (header, text in it, the bug to put there, harness, proofs that must now fail)
SEEDED = [
    # the fault libFuzzer found in 2026: 12- and 20-bit PCM went through the 32-bit reader
    ("vc/wav_scan.h", "(w->bits != 8 && w->bits != 16 && w->bits != 24 && w->bits != 32)", "w->bits < 8",
     "wav.c", ["prove_scan"]),
    ("vc/wav_scan.h", "if (len == 0xFFFFFFFFu || len > size - body)", "if (len == 0xFFFFFFFFu)", "wav.c", ["prove_scan"]),
    ("vc/wav_scan.h", "size - body >= 16", "size - body >= 14", "wav.c", ["prove_scan"]),
    ("vc/wav_scan.h", "w->data_bytes - *at < stride", "w->data_bytes - *at == 0", "wav.c", SAMPLES),
]


def run(command):
    return subprocess.run(command, capture_output=True, text=True, timeout=900)


def cbmc(source, function, include, work):
    """CBMC's verdict on one function: True proved, False a counterexample. Anything else ends the run."""
    program, contracted = work / "proof.gb", work / "contracts.gb"
    for command in (["goto-cc", "-DVC_PROOF_BUILD", "-I", str(include), "--function", function, "-o", str(program),
                     str(source)],
                    ["goto-instrument", "--apply-loop-contracts", str(program), str(contracted)]):
        step = run(command)
        if step.returncode:
            sys.exit(f"{function}: {command[0]} failed\n{step.stdout}{step.stderr}")
    result = run(["cbmc", str(contracted), "--sat-solver", "cadical", "--unwind", "40", "--unwinding-assertions",
                  "--bounds-check", "--pointer-check", "--pointer-overflow-check", "--signed-overflow-check",
                  "--unsigned-overflow-check", "--div-by-zero-check"])
    if result.returncode == 0 and "VERIFICATION SUCCESSFUL" in result.stdout:
        return True
    if result.returncode == 10 and "VERIFICATION FAILED" in result.stdout:
        return False
    sys.exit(f"{function}: cbmc did not give a verdict (exit {result.returncode})\n{result.stdout[-3000:]}{result.stderr}")


def timed(source, function, include, work):
    start = time.monotonic()
    proved = cbmc(source, function, include, work)
    return proved, time.monotonic() - start


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--list", action="store_true", help="name the proofs and seeded bugs, run nothing")
    args = parser.parse_args()
    if args.list:
        for harness, functions in PROOFS.items():
            print("\n".join(f"proof   {harness}: {name}" for name in functions))
        print("\n".join(f"seeded  {header}: {bug!r} for {text!r}" for header, text, bug, _, _ in SEEDED))
        return 0
    missing = [tool for tool in ("cbmc", "goto-cc", "goto-instrument") if not shutil.which(tool)]
    if missing:
        sys.exit(f"not found: {', '.join(missing)}. Install CBMC 6: https://github.com/diffblue/cbmc/releases")

    failures = 0
    with tempfile.TemporaryDirectory() as directory:
        work = Path(directory)
        for harness, functions in PROOFS.items():
            for function in functions:
                proved, seconds = timed(HERE / harness, function, INCLUDE, work)
                failures += not proved
                print(f"{'PROVED' if proved else 'FAILED'}  {function}  {seconds:.1f} s", flush=True)
        for number, (header, text, bug, harness, functions) in enumerate(SEEDED):
            include = work / f"seeded{number}"
            shutil.copytree(INCLUDE / "vc", include / "vc")
            source = (include / header).read_text(encoding="utf-8")
            if source.count(text) != 1:
                sys.exit(f"seeded bug {number}: {text!r} must occur exactly once in {header}")
            (include / header).write_text(source.replace(text, bug), encoding="utf-8")
            for function in functions:
                proved, seconds = timed(HERE / harness, function, include, work)
                failures += proved
                print(f"{'MISSED' if proved else 'CAUGHT'}  {function} with {bug!r}  {seconds:.1f} s", flush=True)
    print("all proved, all seeded bugs caught" if not failures else f"{failures} wrong")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
