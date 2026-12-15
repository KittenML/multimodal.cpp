"""Exercise the standalone GGUF preflight with the pinned FP32 export."""

import shutil
import struct
import subprocess
import sys
import tempfile
from pathlib import Path


def run(checker, model, code, message):
    result = subprocess.run([checker, model], capture_output=True, text=True, timeout=10)
    output = result.stdout + result.stderr
    if result.returncode != code or message not in output:
        raise AssertionError(f"{model.name} exited {result.returncode}\n{output}")
    print(f"{model.name}: {message}")


def main(checker, model):
    run(checker, model, 0, "GGUF structure verified")
    with model.open("rb") as source:
        header = source.read(45472)
    name = b"blk.0.time_attn_qkv.weight"
    name_offset = header.index(name)
    dims = name_offset + len(name) + 4
    cases = (
        ("architecture", header.index(b"bs_roformer"), b"xx_roformer", "expected the bs_roformer architecture"),
        ("name", name_offset, b"xlk", "missing or mistyped tensor"),
        ("type", dims + 16, struct.pack("<I", 26), "missing or mistyped tensor"),
        ("shape", dims, struct.pack("<QQ", 512, 768), "unexpected tensor shape"),
        ("offset", dims + 20, struct.pack("<Q", 1), "expected a GGUF v3"),
    )
    with tempfile.TemporaryDirectory() as work:
        truncated = Path(work) / "truncated.gguf"
        truncated.write_bytes(header[:100])
        run(checker, truncated, 1, "unexpected anvuew FP32 file size")

        for label, offset, replacement, error in cases:
            modified = Path(work) / f"{label}.gguf"
            shutil.copyfile(model, modified)
            with modified.open("r+b") as output:
                output.seek(offset)
                output.write(replacement)
            run(checker, modified, 1, error)
            modified.unlink()
    run(checker, model, 0, "GGUF structure verified")


if __name__ == "__main__":
    main(Path(sys.argv[1]).resolve(), Path(sys.argv[2]))
