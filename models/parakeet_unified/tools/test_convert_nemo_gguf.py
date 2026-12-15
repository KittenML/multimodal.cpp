#!/usr/bin/env python3
"""Check conversion rejection and, with a publisher archive, the full golden GGUF."""

import argparse
import hashlib
from pathlib import Path
import subprocess
import sys
import tempfile

GOLDEN = "5602c50cc2f7313024079c13487eb715945d9c25b585efa7027a70496c0d4e92"
CONVERTER = Path(__file__).with_name("convert_nemo_gguf.py")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path)
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as directory:
        archive = Path(directory) / "malformed.nemo"
        archive.write_bytes(b"malformed checkpoint")
        output = Path(directory) / "model.gguf"
        output.write_bytes(b"previous output")
        command = [sys.executable, CONVERTER]
        result = subprocess.run([*command, archive, output], capture_output=True, text=True)
        if result.returncode != 1 or "checkpoint SHA-256 mismatch" not in result.stderr:
            raise SystemExit(f"malformed checkpoint was not rejected cleanly: {result}")
        if output.read_bytes() != b"previous output":
            raise SystemExit("failed conversion replaced the previous output")
        print("PASS malformed checkpoint rejection and output preservation")
        if args.checkpoint:
            subprocess.run([*command, args.checkpoint, output], check=True)
            with output.open("rb") as stream:
                digest = hashlib.file_digest(stream, "sha256").hexdigest()
            if digest != GOLDEN:
                raise SystemExit(f"unexpected converted GGUF digest: {digest}")
            print(f"PASS full checkpoint conversion, SHA-256 {digest}")


if __name__ == "__main__":
    main()
