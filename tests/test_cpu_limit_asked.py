#!/usr/bin/env python3
"""A CPU quota hides no CPU, so a thread count taken from the system alone is too high in a container. Every engine
source that counts CPUs must include vc/platform/usable_cpus.h or be listed here with the reason why not. This reads
the sources; tools/check_cpu_limit.py counts the threads of the real engines."""
import pathlib, re, sys

COUNTS = re.compile(r"hardware_concurrency\(|sched_getaffinity\(|_SC_NPROCESSORS|omp_get_num_procs\(")
ASKS = re.compile(r"usable_cpus\.h")
EXEMPT = {
    # as on main, see threads_from()
    "models/sano/src/engine.h": "fewer threads were slower",
    "models/kokoro/cpu/backend_cpu.cc": "fewer threads were slower",
    "models/sano/hip/src/engine.cpp": "helper threads beside a GPU",
    # not in any package
    "models/indic/cpu/src/plugin_cpu.cc": "the packaged engine is indic/phone",
    "models/whisper/cpu/plugin_cpu.cc": "the packaged engine is whisper/ggml",
    # the count comes from elsewhere
    "models/kitten_tts/kt2n/src/core/verify.cc": "a developer check",
    "models/kitten_tts/lite/src/engine/cpu_affinity.cpp": "places the threads it is given",
    "models/kitten_tts/tts08/src/engine/cpu_affinity.cpp": "places the threads it is given",
    "models/kitten_tts/lite/src/backend/cpu/omp_shim/kmp_shim.cpp": "the CLI and the catalog give the count",
    "models/kitten_tts/tts08/src/backend/cpu/omp_shim/kmp_shim.cpp": "the CLI and the catalog give the count",
    "models/kokoro/cpu/engine/mm_kokoro.cpp": "asks only where its threads may run",
    "models/kitten_tts/lite/src/backend/cpu/omp_shim/omp.h": "declarations",
    "models/kitten_tts/tts08/src/backend/cpu/omp_shim/omp.h": "declarations",
    # short work while a model loads
    "models/media/cpu_core_binding.h": "places the threads it is given",
    "models/media/parallel_load.h": "loading",
    "models/media/weight_ring.h": "loading",
    "models/media/qwen_image_21_checkpoint.cc": "loading",
    "models/media/minimax_h3_weights.cc": "loading",
}
SKIP = re.compile(r"/(third_party|tools|tests|bench)/|_test\.|bench")

root = pathlib.Path(sys.argv[1] if len(sys.argv) > 1 else pathlib.Path(__file__).parent.parent)
silent = []
for path in sorted((root / "models").rglob("*")):
    name = path.relative_to(root).as_posix()
    if path.suffix not in (".c", ".cc", ".cpp", ".h", ".hpp") or SKIP.search(name) or name in EXEMPT:
        continue
    text = path.read_text(errors="replace")
    if COUNTS.search(text) and not ASKS.search(text):
        silent.append(name)
if silent:
    sys.exit("these count CPUs without vc/platform/usable_cpus.h:\n  " + "\n  ".join(silent))
