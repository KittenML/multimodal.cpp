"""Check that a --kitten or --only package offers what its runners can run, and no more."""

from argparse import Namespace
import json
import os
from pathlib import Path
import re
import shutil
import struct
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import mock
from zipfile import ZipFile

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import check_glibc_floor
import check_windows_dlls
import package_release
import package_runtime
from package_runtime import prepare_runtimes
from package_release import (KITTEN_RUNNERS, ROOT, archive_basename, bundle_duplicate_windows_dlls, ios_runners,
                             needs_espeak, only_runners, package, package_models, prune_catalog)


platforms = json.loads((ROOT / "packaging/runners.json").read_text(encoding="utf-8"))["platforms"]
kitten = {path.stem for path in (ROOT / "models/catalog").glob("kitten-*.json")}
for platform in ("linux-arm64-cpu", "linux-x64-cpu", "linux-x64-cuda"):
    runners = [(name, recipe, "cpu") for name, recipe in platforms[platform].items() if name in KITTEN_RUNNERS]
    with TemporaryDirectory(prefix="mm-kitten-package-") as tmp:
        catalog = Path(tmp) / "share/multimodal/catalog"
        shutil.copytree(ROOT / "models/catalog", catalog)
        prune_catalog(Path(tmp), runners)
        kept = {path.stem: json.loads(path.read_text(encoding="utf-8")) for path in catalog.glob("*.json")}
    assert set(kept) == kitten, (platform, sorted(kept))
    # q8_0 needs the runner that serves other models; only ternary is packaged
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


def pe_file(imports, delayed):
    """A 64-bit PE file with one section: only the headers and tables that the loader reads for DLL names."""
    start = 0x1000  # the section's address; its data follow the headers
    tables, names = 20 * (len(imports) + 1) + 32 * (len(delayed) + 1), b""
    entries = {20: b"", 32: b""}
    for size, field, dlls in ((20, 12, imports), (32, 4, delayed)):
        for name in dlls:
            entry = bytearray(size)
            struct.pack_into("<I", entry, field, start + tables + len(names))
            entries[size] += entry
            names += name.encode() + b"\0"
        entries[size] += bytes(size)
    data = entries[20] + entries[32] + names
    header = bytearray(0x40 + 24 + 240 + 40)
    header[:2], header[0x40:0x44] = b"MZ", b"PE\0\0"
    struct.pack_into("<I", header, 0x3C, 0x40)
    struct.pack_into("<H12xH", header, 0x40 + 6, 1, 240)
    struct.pack_into("<H", header, 0x40 + 24, 0x20B)
    struct.pack_into("<I", header, 0x40 + 24 + 112 + 8, start)
    struct.pack_into("<I", header, 0x40 + 24 + 112 + 8 * 13, start + len(entries[20]))
    struct.pack_into("<4I", header, 0x40 + 24 + 240 + 8, len(data), start, len(data), len(header))
    return bytes(header) + data


# A Windows package brings every DLL that is not part of Windows.
with TemporaryDirectory(prefix="mm-dlls-") as tmp:
    runner = Path(tmp) / "video"
    runner.mkdir()
    (runner / "server.exe").write_bytes(pe_file(["KERNEL32.dll", "Engine.dll", "api-ms-win-crt-heap-l1-1-0.dll"], []))
    (runner / "engine.dll").write_bytes(pe_file(["libomp.dll"], ["WS2_32.dll"]))
    (runner / "libomp.dll").write_bytes(pe_file([], []))
    assert check_windows_dlls.check_windows_dlls(Path(tmp)) == 3
    (runner / "engine.dll").write_bytes(pe_file(["libomp140.x86_64.dll"], ["vulkan-1.dll"]))
    try:
        check_windows_dlls.check_windows_dlls(Path(tmp))
        raise AssertionError("missing DLLs were accepted")
    except ValueError as error:
        assert str(error).splitlines()[1:-1] == [
            "video/engine.dll: needs libomp140.x86_64.dll, which neither the package nor Windows has",
            "video/engine.dll: needs vulkan-1.dll, which neither the package nor Windows has"], error

# Runners share the DLLs that they have in common, except those that VieNeu loads by name from its own folder.
with TemporaryDirectory(prefix="mm-shared-dlls-") as tmp:
    runtime = Path(tmp) / "runtime"
    for name in ("vieneu", "vieneu-cpu"):
        (Path(tmp) / name).mkdir()
        for dll in ("soxr.dll", "libomp.dll"):
            (Path(tmp) / name / dll).write_bytes(dll.encode())
    bundle_duplicate_windows_dlls(runtime, [("vieneu", {}, "cuda"), ("vieneu-cpu", {}, "cpu")])
    assert sorted(path.relative_to(tmp).as_posix() for path in Path(tmp).rglob("*.dll")) == [
        "runtime/dlls/1/libomp.dll", "vieneu-cpu/soxr.dll", "vieneu/soxr.dll"]

manifest = json.loads((ROOT / "packaging/runners.json").read_text(encoding="utf-8"))


def package_runners(key):
    """The (name, recipe, backend) list of a full package, CPU fallbacks included."""
    backend = key.rsplit("-", 1)[1]
    runners = [(name, recipe, backend) for name, recipe in platforms[key].items()]
    if fallback := manifest["cpu_fallbacks"].get(key):
        runners += [(name + "-cpu" if name in platforms[key] else name, recipe, "cpu")
                    for name, recipe in platforms[fallback].items()]
    return runners


def refusal(key, only, runners=None):
    try:
        only_runners(runners or package_runners(key), only, key)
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

for only, unknown in (("kokoro,nope", "nope"), ("", "(none)")):
    message = refusal("linux-arm64-cpu", only)
    assert message.startswith(f"unknown runner or model {unknown} for linux-arm64-cpu\nhint: choose from kokoro, "), message
    assert "\nor a model: " in message and "kitten-tts-nano-0.8" in message, message


def chosen(key, only, runners=None):
    return [name for name, _, _ in only_runners(runners or package_runners(key), only, key)]


# A model, an alias or name:precision stands for the runners the package uses for it; a runner name stays a runner.
assert chosen("linux-x64-cpu", "kitten-tts-nano-0.8") == ["kitten-tts"]
assert chosen("linux-x64-cpu", "kitten-tts-nano-0.8-int8") == ["kitten-tts"]  # a precision's alias
assert chosen("linux-x64-cpu", "whisper-1") == ["whisper"]  # a model's alias
assert chosen("linux-x64-cuda", "kitten-tts-2-gguf:ternary") == ["kitten2", "kitten2-cpu"]
assert chosen("linux-x64-cuda", "kitten-tts-2-gguf") == ["ggml-tts", "kitten2", "ggml-tts-cpu", "kitten2-cpu"]
assert chosen("linux-x64-cuda", "kitten-tts-2-gguf:q8_0") == ["ggml-tts", "ggml-tts-cpu"]
assert chosen("linux-x64-cpu", "kitten-tts-2-gguf") == ["ggml-tts", "kitten2"]
assert chosen("linux-arm64-cpu", "kitten-tts-2-gguf") == ["ggml-tts", "kitten2"]
for only in ("gguf-asr", "parakeet:q8_0", "qwen3-asr:q8_0"):
    assert chosen("linux-arm64-cpu", only) == ["gguf-asr"], only
assert chosen("windows-x64-cpu", "kokoro,qwen3-asr:q8_0") == ["kokoro", "gguf-asr"]
phone = [(name, recipe, "cpu") for name, recipe in platforms["android-arm64"].items()]
assert chosen("android-arm64", "qwen3-tts-base", phone) == ["qwen-tts"]
assert chosen("linux-arm64-cpu", "ast-audioset") == ["cohere-asr"]
assert chosen("linux-arm64-cpu", "vieneu-v3-turbo:int8") == ["vieneu"]
assert refusal("linux-arm64-cpu", "kokoro:int3").startswith("kokoro:int3 cannot run from a linux-arm64-cpu package\n")
# A package without the runner of one precision names the ones it has.
only_kitten = [entry for entry in package_runners("linux-arm64-cpu") if entry[0] in KITTEN_RUNNERS]
assert refusal("linux-arm64-cpu", "kitten-tts-2-gguf:q8_0", only_kitten).endswith(
    "\nkitten-tts-2-gguf has these precisions there: ternary")
# The iPhone app takes one recipe for each runner name from the Mac release; a model in either of the two resolves.
iphone = ios_runners(platforms)
assert chosen("ios-arm64-metal", "ltx-2.5-dev,kitten-tts-mini-0.8", iphone) == ["video", "kitten-tts"]
# The app takes every Mac runner that is not marked "iphone": false, so each of them needs a route in build_ios.sh.
cases = (ROOT / "packaging/ios/build_ios.sh").read_text(encoding="utf-8").split("case $framework in", 1)[1].split("esac", 1)[0]
routes = {name for line in cases.splitlines() for name in line.partition(")")[0].strip().split("|")}
parts = [platforms[f"macos-arm64-{backend}"] for backend in ("metal", "cpu")]
in_app = {name for part in parts for name in part if all(other.get(name, {}).get("iphone", True) for other in parts)}
assert "whisper" in routes and in_app <= routes, f"packaging/ios/build_ios.sh has no route for {sorted(in_app - routes)}"
# Every model the CLI runs from a package can be asked for by name there (test_package_models.py lists the gaps).
for key in platforms:
    runners = phone if key == "android-arm64" else package_runners(key)
    for model in package_models(runners, key)[0]:
        assert only_runners(runners, model, key), (key, model)
# Every runner can be named alone: its SDK recipe is its own or its sdk_owner's, never a path into another runner's cache.
for key, profile in platforms.items():
    for name, recipe in profile.items():
        assert [kept for kept, _, _ in only_runners(package_runners(key), name, key)][:1] in ([name], [name + "-cpu"])
        assert "../../" not in json.dumps(recipe), (key, name, "borrows an SDK that only another runner's build makes")
        if owner := recipe.get("sdk_owner"):
            assert profile[owner].get("sdk"), (key, name, owner)

# A Linux Arm64 runner built for Armv8.2 is marked, so the CLI refuses it on a CPU without those instructions.
for name, recipe in platforms["linux-arm64-cpu"].items():
    assert bool(recipe.get("needs_armv8_2")) == ("armv8.2-a+dotprod" in json.dumps(recipe)), name

# The iPhone app takes --only too, by engine or by model, and a smaller app is named for its runners.
assert {"whisper", "kokoro", "sano", "mithi"} <= {name for name, _, _ in iphone} and len(iphone) == len({n for n, _, _ in iphone})
for only in ("whisper, kokoro", "whisper-turbo:q4_k,kokoro"):
    picked = only_runners(iphone, only, "ios-arm64-metal")
    assert archive_basename("v1", "ios-arm64", picked, False, only) == "multimodal-v1-ios-arm64-kokoro+whisper", only
assert archive_basename("v1", "ios-arm64", iphone, False, None) == "multimodal-v1-ios-arm64"
ios = dict(platform="ios-arm64", backend="metal", version="v1", only="nope", kitten=False, runners=None, assemble=None,
           export_runners=None, glibc_floor=None, vck_sdk=None, vck_only=False)
for wrong, message in ((dict(backend="cpu"), "ios-arm64 is built for Metal"),
                       (dict(only=None, runners="whisper"), "ios-arm64 is built as one app")):
    try:
        package(Namespace(**ios | wrong))
    except ValueError as error:
        assert str(error).startswith(message), error
    else:
        raise AssertionError(f"ios-arm64 accepted {wrong}")

# Runner parts of a smaller package would take a full export's name, and assembling takes no choice.
for option in ("assemble", "export_runners"):
    args = dict(platform="linux-x64", backend="cpu", only="kokoro", runners=None, assemble=None, export_runners=None)
    try:
        package(Namespace(**args | {option: Path("parts")}))
    except ValueError as error:
        assert str(error).startswith("--only cannot be used with"), error
    else:
        raise AssertionError(f"--only with {option} was accepted")


def windows_archives(root, backend, only):
    """Exercise real runtime selection, manifests and packaging with stand-in binaries and ZIP writing."""
    root.mkdir()

    def file(name, text="test data"):
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")

    for name in ("CMakePresets.json", "packaging/runners.json"):
        file(name, (ROOT / name).read_text(encoding="utf-8"))
    shutil.copytree(ROOT / "models/catalog", root / "models/catalog")
    for name in (
        "LICENSE", "NOTICE", "tools/multimodal/ui/OFL.txt", "models/sano/NOTICE",
        "models/sano/hip/third_party/httplib/LICENSE", "packaging/licenses/silero-vad.txt",
        "packaging/licenses/umap-learn.txt", "packaging/licenses/hdbscan.txt", "packaging/licenses/nlohmann-json.txt",
        "ffmpeg/bin/ffmpeg.exe", "ffmpeg/share/licenses/ffmpeg/COPYING",
        "espeak/libespeak-ng.dll", "espeak/espeak-ng-data/phontab", "espeak/share/licenses/espeak-ng/COPYING",
    ):
        file(name)
    libraries = ("cudart64_13.dll", "cublas64_13.dll", "cublasLt64_13.dll", "cufft64_12.dll")
    for name in libraries:
        file(f"cuda/bin/{name}")

    def cli(args, _recipes, _build, stage, _env):
        file(stage / "bin/multimodal.exe", args.backend)
        shutil.copytree(ROOT / "models/catalog", stage / "share/multimodal/catalog")

    def runner(name, recipe, _profile, _build, _cache, variables, stage, _env, _ffmpeg, _ggml, _vck):
        destination = stage / "libexec/multimodal" / name
        file(destination / "multimodal-server.exe", variables["backend"])
        if recipe.get("shared_ggml"):
            file(destination / "ggml.dll", variables["backend"])

    def zip_archive(output, name, stage, windows, _backend, _jobs, _quick):
        assert windows
        archive = output / f"{name}.zip"
        with ZipFile(archive, "w") as zipped:
            for path in stage.rglob("*"):
                if path.is_file():
                    zipped.write(path, path.relative_to(stage))
        return [archive]

    def cuda_notice(command, _env, _log):
        assert command[0] == "curl" and command[-2] == "-o", command
        file(command[-1])

    win_os = SimpleNamespace(**vars(os))
    win_os.name = "nt"
    fake_program = mock.Mock()
    fake_program.check_output.return_value = "a" * 40
    output = root / "output"
    with (mock.patch("platform.system", return_value="Windows"),
          mock.patch("platform.machine", return_value="AMD64"),
          mock.patch.object(package_runtime, "os", win_os),
          mock.patch.dict(os.environ, {"SYSTEMROOT": str(root), "CUDA_PATH": str(root / "cuda"),
                                      "MULTIMODAL_FFMPEG_ROOT": str(root / "ffmpeg"),
                                      "MULTIMODAL_ESPEAK_ROOT": str(root / "espeak")}),
          mock.patch.multiple(package_release, ROOT=root, os=win_os, subprocess=fake_program,
                              run=cuda_notice, build_cli=cli, build_runner=runner, archive_release=zip_archive,
                              check_cli=mock.Mock(), check_installed=mock.Mock(),
                              check_windows_dlls=mock.Mock(return_value=0), stage_iphone=mock.Mock())):
        package(Namespace(version="v1", platform="windows-x64", backend=backend, output=output,
                          only=only, kitten=False, runners=None, assemble=None, export_runners=None,
                          check_only=False, vck_only=False, vck_sdk=None, preview=False,
                          quick_archive=False, glibc_floor=None))
    archives = {}
    for path in sorted(output.glob("*.zip")):
        with ZipFile(path) as zipped:
            archives[path.stem] = {name: zipped.read(name) for name in zipped.namelist()}
    return archives, libraries


with TemporaryDirectory(prefix="mm-windows-archives-") as tmp:
    fixtures = Path(tmp)
    cpu_only, _ = windows_archives(fixtures / "cpu-only", "cuda", "indic")
    assert cpu_only == windows_archives(fixtures / "explicit-cpu", "cpu", "indic")[0]
    assert list(cpu_only) == ["multimodal-v1-windows-x64-cpu-indic"]
    cpu_archive = next(iter(cpu_only.values()))
    assert cpu_archive["bin/multimodal.exe"] == b"cpu"
    assert not any("cuda-" in name or name.startswith("RUNTIME.txt") for name in cpu_archive)
    assert cpu_archive["libexec/multimodal/indic/multimodal-server.exe"] == b"cpu"

    for only, suffix in (("image,sano", "-image+sano"), (None, "")):
        archives, libraries = windows_archives(fixtures / ("selected" if only else "full"), "cuda", only)
        name = f"multimodal-v1-windows-x64-cuda{suffix}"
        assert set(archives) == {name, f"{name}-runtime"}
        app, runtime = archives[name], archives[f"{name}-runtime"]
        prefix = "libexec/multimodal/"
        assert app["bin/multimodal.exe"] == b"cuda"
        assert app[f"{prefix}image/multimodal-server.exe"] == b"cuda"
        assert app[f"{prefix}image-cpu/multimodal-server.exe"] == b"cpu"
        assert app[f"{prefix}sano/multimodal-server.exe"] == b"cpu"
        expected_cuda = {"image"} if only else set(platforms["windows-x64-cuda"])
        assert set(app[f"{prefix}runtime/cuda-runners.txt"].decode().splitlines()) == expected_cuda
        assert set(app[f"{prefix}runtime/cuda-libraries.txt"].decode().splitlines()) == {"13000", *libraries}
        assert all(f"{prefix}runtime/{library}" in runtime and f"{prefix}runtime/{library}" not in app
                   for library in libraries)
        if not only:
            assert app[f"{prefix}indic/multimodal-server.exe"] == b"cpu"


# A CUDA or ROCm ggml built without tools/ggml_cuda_report_failure.patch ends the server when the card is full.
gpu_ggml = ("GGML_CUDA=ON", "GGML_HIP=ON", "ENGINE_ENABLE_CUDA=ON", "ENGINE_ENABLE_HIP=ON")
assert "ggml_cuda_report_failure" in (ROOT / "tools/package_release.py").read_text(encoding="utf-8")  # the shared ggml
for platform, runners in platforms.items():
    for name, recipe in runners.items():
        steps = " ".join(arg for command in recipe.get("sdk", []) for arg in command)
        scripts = [ROOT / "tools" / script for script in re.findall(r"build_\w+\.(?:sh|ps1)", steps)]
        steps += "".join(script.read_text(encoding="utf-8") for script in scripts if script.is_file())
        assert not any(flag in steps for flag in gpu_ggml) or "ggml_cuda_report_failure" in steps, \
            f"{platform} {name} builds a GPU ggml without the out-of-memory patch"

# The build page lists every runner.
page = (ROOT / "docs/build.md").read_text(encoding="utf-8")
missing = sorted({name for runners in platforms.values() for name in runners if f"| `{name}` |" not in page})
assert not missing, f"docs/build.md, Smaller builds, lacks {missing}"

# On Windows the packager needs the folders release_windows_deps.ps1 prepares, and says so.
with mock.patch("platform.system", return_value="Windows"):
    try:
        prepare_runtimes(Path("cache"), Path("stage"), None, {}, None)
    except ValueError as error:
        assert "release_windows_deps.ps1 -RuntimeFiles" in str(error), error
    else:
        raise AssertionError("missing runtime folders were accepted")
