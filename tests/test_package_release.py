"""Check that a --kitten package offers the KittenML models and precisions its runners can run, and no others."""

import json
from pathlib import Path
import shutil
import sys
from tempfile import TemporaryDirectory

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import check_glibc_floor
from package_release import KITTEN_RUNNERS, ROOT, prune_catalog


platforms = json.loads((ROOT / "packaging/runners.json").read_text(encoding="utf-8"))["platforms"]
kitten = {path.stem for path in (ROOT / "models/catalog").glob("kitten-*.json")}
# The full-size Kitten TTS 2 runs on the CPU through a runner that serves other models too, so a CPU package lacks it.
for platform, absent in (("linux-x64-cpu", {"kitten-tts-2-gguf"}), ("linux-x64-cuda", set())):
    runners = [(name, recipe, "cpu") for name, recipe in platforms[platform].items() if name in KITTEN_RUNNERS]
    with TemporaryDirectory(prefix="mm-kitten-package-") as tmp:
        catalog = Path(tmp) / "share/multimodal/catalog"
        shutil.copytree(ROOT / "models/catalog", catalog)
        prune_catalog(Path(tmp), runners)
        kept = {path.stem: json.loads(path.read_text(encoding="utf-8")) for path in catalog.glob("*.json")}
    assert set(kept) == kitten - absent, (platform, sorted(kept))
    if "kitten-tts-2-gguf" in kept:  # q8_0 needs the runner that serves other models; only ternary is packaged
        assert list(kept["kitten-tts-2-gguf"]["precisions"]) == ["ternary"]

# The glibc floor check, on readelf's output for a runner and the libstdc++ beside it.
NEEDS = """Version symbols section '.gnu.version' contains 2 entries:
  000:   0 (*local*)       2 (GLIBC_2.36)
Version needs section '.gnu.version_r' contains 2 entries:
  000000: Version: 1  File: libc.so.6  Cnt: 1
  0x0010:   Name: {glibc}  Flags: none  Version: 3
  0x0020: Version: 1  File: libstdc++.so.6  Cnt: 1
  0x0030:   Name: {glibcxx}  Flags: none  Version: 2
"""
ENTRY = " 0x0000000000000001 (NEEDED)             Shared library: [{}]\n"
DEFINES = """Version definition section '.gnu.version_d' contains 2 entries:
  000000: Rev: 1  Flags: BASE  Index: 1  Cnt: 1  Name: libstdc++.so.6
  0x001c: Rev: 1  Flags: none  Index: 2  Cnt: 2  Name: GLIBCXX_3.4.33
  0x0038: Parent 1: GLIBCXX_3.4.32
"""


def floor_problems(glibc, glibcxx, *libraries):
    outputs = {"runner": "".join(map(ENTRY.format, libraries)) + NEEDS.format(glibc=glibc, glibcxx=glibcxx),
               "libstdc++.so.6": DEFINES}
    with TemporaryDirectory(prefix="mm-floor-") as tmp:
        for name in outputs:
            (Path(tmp) / name).write_bytes(b"\x7fELF")
        real, check_glibc_floor.subprocess.check_output = (check_glibc_floor.subprocess.check_output,
                                                           lambda command, **_: outputs[command[-1].name])
        try:
            check_glibc_floor.check_glibc_floor(Path(tmp), "2.36")
        except ValueError as error:
            return str(error).splitlines()[1:-1]  # without the headline and the hint
        finally:
            check_glibc_floor.subprocess.check_output = real
    return []


assert floor_problems("GLIBC_2.36", "GLIBCXX_3.4.33", "libc.so.6", "libstdc++.so.6") == []
assert floor_problems("GLIBC_ABI_DT_RELR", "GLIBCXX_3.4.33", "libc.so.6") == []
assert floor_problems("GLIBC_2.38", "GLIBCXX_3.4.34", "libc.so.6", "libgomp.so.1") == [
    "runner: needs libgomp.so.1, which the package does not bundle",
    "runner: needs GLIBC_2.38 from libc.so.6, newer than glibc 2.36",
    "runner: needs GLIBCXX_3.4.34, which the bundled libstdc++.so.6 lacks",
]
