#!/usr/bin/env python3
"""Self-check for get_asr_model.usable_cpus: a cgroup v2 CPU quota caps the thread default."""
import os
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from get_asr_model import usable_cpus  # noqa: E402

visible = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else os.cpu_count() or 4
with tempfile.TemporaryDirectory() as directory:
    cpu_max = Path(directory) / "cpu.max"
    cpu_max.write_text("1344000 100000\n")
    assert usable_cpus(cpu_max) == min(visible, 13)
    cpu_max.write_text("50000 100000\n")
    assert usable_cpus(cpu_max) == 1
    cpu_max.write_text("max 100000\n")
    assert usable_cpus(cpu_max) == visible
    assert usable_cpus(Path(directory) / "missing") == visible
print("usable_cpus OK")
