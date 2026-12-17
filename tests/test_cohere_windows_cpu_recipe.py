"""Check the Windows CPU package against the Cohere source build guide."""

import json
from pathlib import Path
import re
import shlex
import sys


def cache_flags(args):
    return dict(arg[2:].split("=", 1) for arg in args if arg.startswith("-D") and "=" in arg)


def main():
    root = Path(__file__).resolve().parents[1]
    guide = (root / "docs/build.md").read_text(encoding="utf-8")
    section = guide.split("### Cohere Transcribe\n", 1)[1].split("\n### ", 1)[0]
    windows_flags = re.search(r'Configure ggml with `(-G "Visual Studio[^\x60]+)`', section)
    if windows_flags is None:
        sys.exit("Could not find the Cohere Windows ggml command in docs/build.md")
    expected = cache_flags(shlex.split(windows_flags[1]))

    manifest = json.loads((root / "packaging/runners.json").read_text(encoding="utf-8"))
    recipe = manifest["platforms"]["windows-x64-cpu"]["cohere-asr"]
    commands = [step for step in recipe["sdk"] if step[:2] == ["cmake", "-S"]]
    if len(commands) != 1:
        sys.exit("Expected one Cohere ggml configure command in the Windows CPU recipe")
    actual = cache_flags(commands[0])

    defaults = {
        "BUILD_SHARED_LIBS": "ON",
        "GGML_NATIVE": "ON",
        "GGML_LLAMAFILE": "OFF",
        "GGML_BACKEND_DL": "OFF",
        "GGML_CPU_ALL_VARIANTS": "OFF",
        "GGML_OPENMP": "ON",
    }
    differences = []
    for name, default in defaults.items():
        source_value = expected.get(name, default)
        package_value = actual.get(name, default)
        if source_value != package_value:
            differences.append(f"{name}={package_value} in packaging/runners.json, "
                               f"{name}={source_value} in docs/build.md")
    if differences:
        sys.exit("Cohere Windows CPU recipe disagrees with the build guide:\n  " + "\n  ".join(differences))


if __name__ == "__main__":
    main()
