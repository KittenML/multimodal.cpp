"""Check that a --kitten or --only package offers what its runners can run, and no more."""

from argparse import Namespace
import json
from pathlib import Path
import shutil
import sys
from tempfile import TemporaryDirectory

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import check_glibc_floor
from package_release import KITTEN_RUNNERS, ROOT, archive_basename, needs_espeak, only_runners, package, prune_catalog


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

manifest = json.loads((ROOT / "packaging/runners.json").read_text(encoding="utf-8"))


def package_runners(key):
    """The (name, recipe, backend) list of a full package, CPU fallbacks included."""
    backend = key.rsplit("-", 1)[1]
    runners = [(name, recipe, backend) for name, recipe in platforms[key].items()]
    if fallback := manifest["cpu_fallbacks"].get(key):
        runners += [(name + "-cpu" if name in platforms[key] else name, recipe, "cpu")
                    for name, recipe in platforms[fallback].items()]
    return runners


def refusal(key, only):
    try:
        only_runners(package_runners(key), only, key)
    except ValueError as error:
        return str(error)
    raise AssertionError(f"--only {only} was accepted for {key}")


# A CPU fallback comes with its runner; eSpeak NG only with a runner that loads it; no name of a full package.
cuda = package_runners("linux-x64-cuda")
kokoro = only_runners(cuda, "kokoro", "linux-x64-cuda")
assert [(name, backend) for name, _, backend in kokoro] == [("kokoro", "cuda"), ("kokoro-cpu", "cpu")]
assert needs_espeak(cuda) and needs_espeak(kokoro) and needs_espeak(only_runners(cuda, "sano,whisper", "linux-x64-cuda"))
assert not needs_espeak(only_runners(cuda, "whisper,kitten-tts", "linux-x64-cuda"))
assert archive_basename("v1", "linux-x64-cuda", cuda, False, None) == "multimodal-v1-linux-x64-cuda"
assert archive_basename("v1", "linux-x64-cuda", kokoro, False, "kokoro") == "multimodal-v1-linux-x64-cuda-kokoro"
both = only_runners(cuda, "whisper,kokoro,", "linux-x64-cuda")
assert archive_basename("v1", "linux-x64-cuda", both, False, "whisper,kokoro,").endswith("-cuda-kokoro+whisper")
assert archive_basename("v1", "linux-x64-cuda", cuda, True, None) == "multimodal-v1-linux-x64-cuda-kitten"
assert only_runners(cuda, "kokoro, whisper", "linux-x64-cuda") == both
# On macOS Metal some runners exist only as CPU fallbacks.
metal = only_runners(package_runners("macos-arm64-metal"), "sano", "macos-arm64-metal")
assert [(name, backend) for name, _, backend in metal] == [("sano", "cpu")]

# The catalog keeps only the chosen runners' models.
with TemporaryDirectory(prefix="mm-only-package-") as tmp:
    catalog = Path(tmp) / "share/multimodal/catalog"
    shutil.copytree(ROOT / "models/catalog", catalog)
    prune_catalog(Path(tmp), kokoro)
    assert [path.stem for path in catalog.glob("*.json")] == ["kokoro"]

for only, unknown in (("kokoro,nope", "nope"), ("", "(none)"), ("kitten2", "kitten2")):
    message = refusal("linux-x64-cpu", only)
    assert message.startswith(f"unknown runner {unknown} for linux-x64-cpu\nhint: choose from kokoro, "), message
# Every runner can be named alone: its SDK recipe is its own or its sdk_owner's, never a path into another runner's cache.
for key, profile in platforms.items():
    for name, recipe in profile.items():
        assert [kept for kept, _, _ in only_runners(package_runners(key), name, key)][:1] in ([name], [name + "-cpu"])
        assert "../../" not in json.dumps(recipe), (key, name, "borrows an SDK that only another runner's build makes")
        if owner := recipe.get("sdk_owner"):
            assert profile[owner].get("sdk"), (key, name, owner)

# Runner parts of a smaller package would take a full export's name, and assembling takes no choice.
for option in ("assemble", "export_runners"):
    args = dict(platform="linux-x64", backend="cpu", only="kokoro", runners=None, assemble=None, export_runners=None)
    try:
        package(Namespace(**args | {option: Path("parts")}))
    except ValueError as error:
        assert str(error).startswith("--only cannot be used with"), error
    else:
        raise AssertionError(f"--only with {option} was accepted")

# The build page lists every runner.
page = (ROOT / "docs/build.md").read_text(encoding="utf-8")
missing = sorted({name for runners in platforms.values() for name in runners if f"| `{name}` |" not in page})
assert not missing, f"docs/build.md, Smaller builds, lacks {missing}"
