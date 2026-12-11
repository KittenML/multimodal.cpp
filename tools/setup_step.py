#!/usr/bin/env python3
"""Run a build step and keep the full output in a log."""

from pathlib import Path
import subprocess
import sys


def main():
    if len(sys.argv) < 4 or sys.argv[2] != "--":
        print("Usage: setup_step.py LOG -- COMMAND [ARG ...]", file=sys.stderr)
        return 2
    log = Path(sys.argv[1])
    command = sys.argv[3:]
    print(f"Running {log.stem.replace('-', ' ')}", file=sys.stderr, flush=True)
    try:
        log.parent.mkdir(parents=True, exist_ok=True)
        with log.open("w", encoding="utf-8") as stream:
            code = subprocess.run(command, stdout=stream, stderr=subprocess.STDOUT).returncode
    except OSError as error:
        print(f"Error: {error}", file=sys.stderr)
        return 1
    if code:
        print(f"Error: step exited with status {code}. See {log}.", file=sys.stderr)
    return code


if __name__ == "__main__":
    sys.exit(main())
