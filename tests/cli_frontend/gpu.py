"""Verify GPU architecture checks and memory warnings with fake CUDA and HIP probes."""

import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time


def command(path, script):
    path.write_text("#!/bin/sh\n" + script, encoding="ascii")
    path.chmod(0o700)


def main(binary, catalog, hip, backend="cpu"):
    binary = Path(binary).resolve()
    catalog = Path(catalog).resolve()
    hip = Path(hip).resolve()
    with tempfile.TemporaryDirectory(prefix="multimodal-gpu-") as temp:
        root = Path(temp)
        command(root / "nvidia-smi", """case "$1" in
    --query-gpu=compute_cap) printf '7.5\\n8.9\\n' ;;
    --query-gpu=memory.free) printf '15258\\n24576\\n' ;;
    *) exit 1 ;;
esac
""")
        command(
            root / "rocminfo",
            "printf 'Name: AMD CPU\\nName: gfx1030\\nName: gfx1102:sramecc+:xnack-\\n"
            "Name: gfx1200\\nName: gfx1201\\n'\n",
        )
        env = dict(
            os.environ,
            MULTIMODAL_CATALOG_DIR=str(catalog),
            MULTIMODAL_HOME=str(root / "cache"),
            HF_ENDPOINT="http://127.0.0.1:1",
            PATH=str(root) + os.pathsep + os.environ.get("PATH", ""),
            LD_LIBRARY_PATH=str(hip.parent),
        )
        env.pop("HF_TOKEN", None)

        def check(args, code, message, hint=None, warning=None):
            started = time.monotonic()
            result = subprocess.run([binary, *args], env=env, capture_output=True, text=True, timeout=10)
            elapsed = time.monotonic() - started
            assert result.returncode == code, (args, result)
            assert f"error: {message}" in result.stderr, (args, result)
            if hint:
                assert f"hint: {hint}\n" in result.stderr, (args, result)
            warnings = [line for line in result.stderr.splitlines() if line.startswith("warning:")]
            assert warnings == ([f"warning: {warning}"] if warning else []), (args, result)
            print(f"PASS (exit {code}, {elapsed:.3f} s) multimodal {' '.join(args)}")

        for unsupported, label in (("cuda", "CUDA"), ("rocm", "ROCm"), ("metal", "Metal")):
            if backend != unsupported:
                device = unsupported if unsupported == "metal" else unsupported + ":0"
                check(["run", "kokoro", "Hello", "--device", device], 2,
                      f"{label} is not available in this package")
        assert not (root / "cache" / "models").exists(), "device validation created a download cache"

        if backend == "cuda":
            check(
                ["run", "vieneu", "hello", "--device", "cuda:0"],
                2,
                "vieneu:bf16 requires CUDA compute capability 8.0+; cuda:0 has 7.5",
                "try vieneu:int8 --device cpu",
            )
        elif backend == "rocm":
            check(
                ["pull", "vieneu:bf16", "--device", "rocm:0"],
                2,
                "vieneu:bf16 requires ROCm GPU architecture gfx1100 or gfx1101 or gfx1102 or gfx1103 or "
                "gfx1150 or gfx1151 or gfx1200 or gfx1201; rocm:0 has gfx1030",
                "try vieneu:int8 --device cpu",
            )
        if backend in ("cuda", "rocm"):
            device = backend + ":1"
            check(["run", "vieneu", "--device", device], 1, "vieneu-v3-turbo needs text to speak")
            assert not (root / "cache" / "models").exists(), "architecture gate created a download cache"
            check(
                ["run", "ltx-2.5:q8_0", "a kite", "--device", device],
                3,
                "could not download '",
                warning="ltx-2.5:q8_0 needs about 30 GB and this GPU has 26 GB free (try ltx-2.5:q4_k or --offload auto)",
            )
        if backend == "rocm":
            for device in ("rocm:2", "rocm:3"):
                check(["pull", "vieneu:bf16", "--device", device], 3, "could not download '")
        if backend == "cuda":
            check(
                ["run", "flux:bf16", "a kite", "--device", "cuda:0"],
                3,
                "could not download '",
                warning="flux:bf16 needs about 22 GB and this GPU has 16 GB free (try flux:q8_0 (default) or flux:q4_k)",
            )
            check(
                ["run", "wan2.2-ti2v-5b", "A red kite sways over a grassy field", "--device", "cuda:0",
                 "--size", "512x320", "--set", "frames=9", "--set", "fps=24", "--set", "flow_shift=3",
                 "--steps", "20", "--seed", "42", "-o", str(root / "kite.mp4")],
                3,
                "could not download '",
                warning="wan2.2-ti2v-5b:mixed needs about 24 GB and this GPU has 16 GB free (try wan2.2-ti2v-5b:q4_k or --offload auto)",
            )


if __name__ == "__main__":
    main(*sys.argv[1:])
