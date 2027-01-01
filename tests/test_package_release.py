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
import zipfile
import zlib
from zipfile import ZipFile

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import check_glibc_floor
import check_windows_dlls
import package_release
import package_runtime
from package_runtime import prepare_runtimes
from package_windows_ffmpeg import bundle_video_ffmpeg_from_bin
from package_release import (KITTEN_RUNNERS, ROOT, archive_basename, archive_release, bundle_duplicate_windows_dlls,
                             check_installed, ios_runners, needs_espeak, only_runners, package, package_models,
                             prune_catalog, prune_windows_runtime)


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
    # and takes its place as the default
    assert sorted(kept["kitten-tts-2-gguf"]["precisions"]["ternary"]["default_on"]) == ["cpu", "cuda", "metal", "rocm"]

# A CUDA package's CLI is told the architectures of its runners' code: a GPU older than them gets the CPU.
commands = []
with mock.patch.object(package_release, "run", lambda command, *_: commands.append(command)), TemporaryDirectory() as tmp:
    package_release.build_cli(Namespace(backend="cuda", android=None, version="1", preview=False),
                              platforms["windows-x64-cuda"], Path(tmp), Path(tmp),
                              {"CUDAARCHS": "89", "CMAKE_BUILD_PARALLEL_LEVEL": "1"})
assert "-DCMAKE_CUDA_ARCHITECTURES=89" in commands[0], commands[0]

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

    (runner / "engine.dll").write_bytes(
        pe_file(["MSVCP140.dll"], ["VCRUNTIME140_1.dll"])
        + b"concrt140.ForwardedSymbol\0"
        + "VcOmP140\0".encode("utf-16-le")
    )
    assert check_windows_dlls.windows_dll_references(
        runner / "engine.dll", {"concrt140.dll", "msvcp140_2.dll", "vcomp140.dll"}
    ) == {"msvcp140.dll", "vcruntime140_1.dll", "concrt140.dll", "vcomp140.dll"}

# The denser Windows ZIP still has the normal Deflate format, paths and contents.
with TemporaryDirectory(prefix="mm-windows-zip-") as tmp:
    root = Path(tmp)
    package_root = root / "staged"
    (package_root / "bin").mkdir(parents=True)
    (package_root / "empty").mkdir()
    (package_root / "bin" / "multimodal.exe").write_bytes(b"synthetic ordinary zip fixture" * 100)
    outputs = archive_release(root, "fixture", package_root, True, "cpu", 1)
    assert outputs == [root / "fixture.zip"]
    with zipfile.ZipFile(outputs[0]) as archive:
        assert sorted(archive.namelist()) == ["bin/", "bin/multimodal.exe", "empty/"]
        assert archive.getinfo("bin/multimodal.exe").compress_type == zipfile.ZIP_DEFLATED
        assert archive.read("bin/multimodal.exe") == (package_root / "bin" / "multimodal.exe").read_bytes()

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

# The Windows video runner can use byte-identical FFmpeg DLLs beside the direct bin/ffmpeg.exe.
# SHA-256, not ZIP CRC32 or size alone, decides whether a runner copy can be removed.
ffmpeg_names = ("avcodec-63.dll", "avformat-63.dll", "avutil-61.dll", "libmp3lame.DLL",
                "openh264-7.dll", "opus.dll", "swresample-7.dll", "swscale-10.dll")
msvc = ("concrt140.dll", "msvcp140.dll", "msvcp140_1.dll", "msvcp140_2.dll",
        "msvcp140_atomic_wait.dll", "msvcp140_codecvt_ids.dll", "vcomp140.dll",
        "vcruntime140.dll", "vcruntime140_1.dll")

with TemporaryDirectory(prefix="mm-bin-video-cpu-") as tmp:
    stage = Path(tmp)
    bin_dir = stage / "bin"
    video = stage / "libexec/multimodal/video"
    whisper = stage / "libexec/multimodal/whisper"
    for directory in (bin_dir, video, whisper):
        directory.mkdir(parents=True, exist_ok=True)

    for index, name in enumerate(ffmpeg_names):
        payload = (f"exact ffmpeg DLL {index}\0".encode() * 64)
        (bin_dir / name).write_bytes(payload)
        (video / name).write_bytes(payload)
    for name in msvc:
        payload = f"msvc runtime {name}".encode()
        (bin_dir / name).write_bytes(payload)
        (video / name).write_bytes(payload)
    # A non-identical DLL in a non-video runner is untouched.
    (whisper / "avcodec-63.dll").write_bytes(b"whisper-specific avcodec")

    (video / "libomp.dll").write_bytes(b"shared OpenMP runtime")
    (whisper / "libomp.dll").write_bytes(b"shared OpenMP runtime")
    selected = [("video", {}, "cpu"), ("whisper", {}, "cpu")]
    runtime = stage / "libexec/multimodal/runtime"
    package_release.bundle_windows_shared_dlls(stage, runtime, selected)
    expected_bin_entries = {f"bin/{name}" for name in ffmpeg_names}
    assert set((video / "shared-dlls.txt").read_text(encoding="ascii").splitlines()) == (
        expected_bin_entries | {"1/libomp.dll"})
    assert not any((video / name).exists() for name in ffmpeg_names)
    assert all((bin_dir / name).is_file() for name in ffmpeg_names)
    assert all((video / name).is_file() for name in msvc)
    assert (whisper / "avcodec-63.dll").is_file()

    # Existing runtime/dlls entries survive repeated bin-manifest staging.
    original_manifest = (video / "shared-dlls.txt").read_bytes()
    bundle_video_ffmpeg_from_bin(stage, selected)
    assert (video / "shared-dlls.txt").read_bytes() == original_manifest

with TemporaryDirectory(prefix="mm-bin-video-cuda-shared-") as tmp:
    stage = Path(tmp)
    bin_dir = stage / "bin"
    runtime = stage / "libexec/multimodal/runtime"
    videos = [runtime.parent / name for name in ("video", "video-cpu")]
    for directory in [bin_dir, *videos]:
        directory.mkdir(parents=True)
        for name in ffmpeg_names:
            (directory / name).write_bytes(name.encode())
        (directory / "msvcp140.dll").write_bytes(b"application-local runtime")
    for directory in videos:
        (directory / "z.dll").write_bytes(b"shared only by the runners")

    selected = [("video", {}, "cuda"), ("video-cpu", {}, "cpu")]
    package_release.bundle_windows_shared_dlls(stage, runtime, selected)
    assert [path.name for path in (runtime / "dlls").rglob("*.dll")] == ["z.dll"]
    for directory in videos:
        entries = (directory / "shared-dlls.txt").read_text(encoding="ascii").splitlines()
        assert entries == sorted(["1/z.dll", *(f"bin/{name}" for name in ffmpeg_names)])
        assert sorted(path.name for path in directory.glob("*.dll")) == ["msvcp140.dll"]
    assert all((bin_dir / name).read_bytes() == name.encode() for name in ffmpeg_names)

# Installed --help checks receive bin/, runtime/dlls, shared ggml and CUDA library paths separately.
with TemporaryDirectory(prefix="mm-check-installed-paths-") as tmp:
    stage = Path(tmp) / "stage"
    build = Path(tmp) / "build"
    runtime = stage / "libexec/multimodal/runtime"
    runner = stage / "libexec/multimodal/video"
    for directory in (stage / "bin", build, runtime / "dlls/1", runtime / "ggml/cuda", runner):
        directory.mkdir(parents=True, exist_ok=True)
    (stage / "bin/ffmpeg.exe").write_bytes(b"fake ffmpeg")
    (runner / "multimodal-server.exe").write_bytes(b"fake runner")
    (runner / "shared-dlls.txt").write_text("1/libomp.dll\nbin/avcodec-63.dll\n", encoding="ascii")
    calls = []

    def fake_run(command, env, log, runner_help=False, **_):
        calls.append((command, env, runner_help))
        log.parent.mkdir(parents=True, exist_ok=True)
        if command[0].name == "ffmpeg.exe" and "-L" in command:
            log.write_text("GNU Lesser General Public License\n", encoding="utf-8")
        elif command[0].name == "ffmpeg.exe" and "-encoders" in command:
            log.write_text(" V..... libopenh264\n", encoding="utf-8")

    windows_os = SimpleNamespace(name="nt", pathsep=";")
    with mock.patch.object(package_release, "os", windows_os), mock.patch.object(package_release, "run", fake_run):
        check_installed(stage, [("video", {"shared_ggml": True}, "cuda")], {"PATH": "base"},
                        build / "runtime.log", build, True, runtime)
    runner_call = next((command, env) for command, env, help_call in calls if help_call)
    command, env = runner_call
    assert command[0] == runner / "multimodal-server.exe"
    assert env["PATH"].split(";") == [str(runtime / "dlls/1"), str(runtime / "ggml/cuda"),
                                       str(runtime), str(stage / "bin"), "base"]

with TemporaryDirectory(prefix="mm-bin-video-cuda-") as tmp:
    stage = Path(tmp)
    bin_dir = stage / "bin"
    video = stage / "libexec/multimodal/video"
    video_cpu = stage / "libexec/multimodal/video-cpu"
    for directory in (bin_dir, video, video_cpu):
        directory.mkdir(parents=True, exist_ok=True)

    for index, name in enumerate(ffmpeg_names):
        payload = (f"bin ffmpeg DLL {index}\0".encode() * 64)
        (bin_dir / name).write_bytes(payload)
        (video_cpu / name).write_bytes(payload)
        # CUDA video DLLs may have matching names and sizes while differing in content.
        (video / name).write_bytes((f"cuda video DLL {index}\0".encode() * 64))

    # A real eight-byte CRC32 collision: same size and CRC must still fail the SHA-256 identity gate.
    collision_a = bytes.fromhex("0e8b3f02fe0211a8")
    collision_b = bytes.fromhex("b5b8851ac84e0949")
    assert len(collision_a) == len(collision_b) and zlib.crc32(collision_a) == zlib.crc32(collision_b)
    (bin_dir / "avcodec-collision.dll").write_bytes(collision_a)
    (video_cpu / "avcodec-collision.dll").write_bytes(collision_b)

    # VCRuntime remains separate from the bin-shared FFmpeg path.
    for name in msvc:
        payload = f"msvc runtime {name}".encode()
        (bin_dir / name).write_bytes(payload)
        (video_cpu / name).write_bytes(payload)

    selected = [("video", {}, "cuda"), ("video-cpu", {}, "cpu")]
    bundle_video_ffmpeg_from_bin(stage, selected)
    entries = set((video_cpu / "shared-dlls.txt").read_text(encoding="ascii").splitlines())
    assert entries == {f"bin/{name}" for name in ffmpeg_names}
    assert not any((video_cpu / name).exists() for name in ffmpeg_names)
    assert all((video / name).is_file() for name in ffmpeg_names)
    assert (video_cpu / "avcodec-collision.dll").read_bytes() == collision_b
    assert (bin_dir / "avcodec-collision.dll").read_bytes() == collision_a
    assert all((video_cpu / name).is_file() for name in msvc)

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


# A model, alias or name:precision stands for the runners the package uses for it.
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
assert chosen("windows-x64-cpu", "video") == ["video"]
assert chosen("windows-x64-cuda", "video") == ["video", "video-cpu"]
# The older Wan2.2 model alias stays available beside the new native Wan2.1 runner.
assert chosen("windows-x64-cpu", "wan") == ["video"]
for selector in ("wan", "wan:q4_k", "wan2.2-ti2v-5b"):
    assert chosen("windows-x64-cuda", selector) == ["video", "video-cpu"]
for selector in ("wan2.1", "wan2.1-t2v-1.3b"):
    assert chosen("windows-x64-cuda", selector) == ["wan", "wan-cpu"]
assert set(chosen("windows-x64-cuda", "wan,wan2.1-t2v-1.3b")) == {"video", "video-cpu", "wan", "wan-cpu"}
native_wan = [entry for entry in package_runners("windows-x64-cuda") if entry[0].removesuffix("-cpu") == "wan"]
assert refusal("windows-x64-cuda", "wan", native_wan).startswith("wan cannot run from a windows-x64-cuda package\n")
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
# Every runner can be selected alone: its SDK recipe is its own or its sdk_owner's, never another runner's cache.
for key, profile in platforms.items():
    for name, recipe in profile.items():
        selector = "wan2.1-t2v-1.3b" if name == "wan" else name
        assert [kept for kept, _, _ in only_runners(package_runners(key), selector, key)][:1] in ([name], [name + "-cpu"])
        assert "../../" not in json.dumps(recipe), (key, name, "borrows an SDK that only another runner's build makes")
        if owner := recipe.get("sdk_owner"):
            assert profile[owner].get("sdk"), (key, name, owner)

# Of the CUDA libraries, a Kitten package takes only the runtime and cuBLAS. So the shared ggml must not link NCCL.
assert "-DGGML_CUDA_NCCL=OFF" in manifest["ggml_sdk"]["linux-x64-cuda"]
# The video engine builds its own ggml: without this it brings NCCL into the CUDA download.
assert '"-DCMAKE_CUDA_ARCHITECTURES=$arch" -DGGML_CUDA_NCCL=OFF)' in (ROOT / "tools/build_edge_wan_sdk.sh").read_text(encoding="utf-8")
if os.name != "nt":
    with TemporaryDirectory() as directory:
        toolkit = Path(directory) / "cuda/lib64"
        toolkit.mkdir(parents=True)
        for name in ("cudart", "cublas", "cublasLt", "cufft", "curand", "nvrtc", "nvrtc-builtins", "nvJitLink"):
            (toolkit / f"lib{name}.so.12").touch()
        for extras, count in ((True, 4), (False, 3)):
            common = Path(directory) / f"runtime-{count}"
            common.mkdir()
            copied = package_runtime.gpu_runtime(Path(directory) / "stage", common, "cuda", lambda *_: None,
                                                 {"CUDA_PATH": str(toolkit.parent)}, None, extras)
            names = {path.name for path in copied}
            assert {"libcudart.so.12", "libcublas.so.12", "libcublasLt.so.12"} <= names and len(names) == count, names

# hipBLAS as AMD ships it links rocSOLVER, so the package needs both. Built without it, rocSOLVER stays out.
if os.name != "nt":
    with TemporaryDirectory() as directory:
        rocm = Path(directory) / "rocm"
        for name in ("amdhip64", "hipblas", "rocblas", "hipblaslt", "rocrand", "hsa-runtime64", "amd_comgr",
                     "rocsolver", "roctracer64", "roctx64", "rocprofiler-register", "rocroller"):
            (rocm / "lib" / name).mkdir(parents=True)
            (rocm / "lib" / f"lib{name}.so.1").touch()
        for linked in (b"librocsolver.so.0", b""):
            (rocm / "lib/libhipblas.so.1").write_bytes(linked)
            common = Path(directory) / f"runtime-{len(linked)}"
            common.mkdir()
            package_runtime.gpu_runtime(Path(directory) / f"stage-{len(linked)}", common, "rocm", lambda *_: None,
                                        {"ROCM_PATH": str(rocm), "HIPARCHS": "gfx1100"}, None, False)
            assert (common / "librocsolver.so.1").exists() == bool(linked) and (common / "libhipblas.so.1").exists()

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


def windows_archives(root, backend, only, build=package):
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
        "packaging/licenses/pytorch.txt", "packaging/licenses/mlx.txt", "packaging/licenses/pyannote.txt",
        "packaging/licenses/birefnet.txt", "packaging/licenses/eigen.txt",
        "models/kitten_tts/lite/licenses/spaCy.txt",  # copied for Mithi's native text front end
        "ffmpeg/bin/ffmpeg.exe", "ffmpeg/share/licenses/ffmpeg/COPYING",
        "espeak/libespeak-ng.dll", "espeak/espeak-ng-data/phontab", "espeak/share/licenses/espeak-ng/COPYING",
    ):
        file(name)
    libraries = ("cudart64_13.dll", "cublas64_13.dll", "cublasLt64_13.dll")
    for name in (*libraries, "cufft64_12.dll"):  # the toolkit has cuFFT; nothing shipped links it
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

    # Each leaves a mark, so a test sees which packages it went into.
    def iphone_tool(stage, *_):
        file(stage / "iphone-tool")

    def bundle(stage, *rest, cuda_extras=True):
        if cuda_extras:
            file(stage / "all-gpu-libraries")
        return package_runtime.bundle_release(stage, *rest, cuda_extras=cuda_extras)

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
                              check_windows_dlls=mock.Mock(return_value=0), stage_iphone=iphone_tool,
                              bundle_release=bundle)):
        build(Namespace(version="v1", platform="windows-x64", backend=backend, output=output,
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
        assert not any("cufft" in name for name in (*app, *runtime))
        if not only:
            assert app[f"{prefix}indic/multimodal-server.exe"] == b"cpu"

    # --with-kitten writes the full package's archives and then the Kitten ones, from the runners of the first.
    archives, _ = windows_archives(fixtures / "with-kitten", "cuda", None, package_release.package_with_kitten)
    name = "multimodal-v1-windows-x64-cuda"
    assert set(archives) == {name, f"{name}-runtime", f"{name}-kitten", f"{name}-kitten-runtime"}
    served = {path.split("/")[2] for path in archives[f"{name}-kitten"] if path.endswith("/multimodal-server.exe")}
    assert served == {"kitten2", "kitten2-cpu", "kitten-asr", "kitten-asr-cpu", "kitten-tts"}, served
    assert "libexec/multimodal/image/multimodal-server.exe" in archives[name]
    left_out = {"iphone-tool", "all-gpu-libraries"}
    assert left_out <= set(archives[name]) and not left_out & set(archives[f"{name}-kitten"])
    sums = (fixtures / "with-kitten/output/SHA256SUMS").read_text(encoding="ascii").splitlines()
    assert sorted(line.split()[1] for line in sums) == sorted(f"{archive}.zip" for archive in archives)
    for wrong in (dict(only="kokoro"), dict(kitten=True), dict(runners="kokoro")):
        try:
            package_release.package_with_kitten(Namespace(**dict(
                platform="linux-x64", backend="cpu", only=None, kitten=False, runners=None, vck_only=False,
                check_only=False) | wrong))
        except ValueError as error:
            assert str(error).startswith("--with-kitten adds"), error
        else:
            raise AssertionError(f"--with-kitten accepted {wrong}")


# A CUDA or ROCm ggml built without tools/ggml_cuda_report_failure.patch ends the server when the card is full.
gpu_ggml = ("GGML_CUDA=ON", "GGML_HIP=ON", "ENGINE_ENABLE_CUDA=ON", "ENGINE_ENABLE_HIP=ON")
assert "ggml_cuda_report_failure" in (ROOT / "tools/package_release.py").read_text(encoding="utf-8")  # the shared ggml
assert "ggml_cuda_report_failure_pool" in (ROOT / "tools/package_release.py").read_text(encoding="utf-8")
assert "ggml_cuda_flash_f32_sums" in (ROOT / "tools/package_release.py").read_text(encoding="utf-8")
for platform, runners in platforms.items():
    for name, recipe in runners.items():
        steps = " ".join(arg for command in recipe.get("sdk", []) for arg in command)
        scripts = [ROOT / "tools" / script for script in re.findall(r"build_\w+\.(?:sh|ps1)", steps)]
        steps += "".join(script.read_text(encoding="utf-8") for script in scripts if script.is_file())
        assert not any(flag in steps for flag in gpu_ggml) or "ggml_cuda_report_failure" in steps \
            or recipe.get("shared_ggml"), \
            f"{platform} {name} builds a GPU ggml without the out-of-memory patch"
        assert platform != "windows-x64-cuda" or not any(flag in steps for flag in gpu_ggml) or name == "video" \
            or "ggml_cuda_report_failure_pool" in steps or recipe.get("shared_ggml"), \
            f"{platform} {name} ends when Windows hands out memory that a full card does not have"
        assert "ENGINE_ENABLE_CUDA=ON" not in steps or "audiocpp_ggml_cuda_flash_f32_sums" in steps \
            or recipe.get("shared_ggml"), \
            f"{platform} {name} builds audio.cpp for CUDA without the long-attention patch"

# The shared ggml of Linux x64 CPU runners has its own threads, which give way beside busy programs. OpenMP's wait differs.
applied = []


def patches_only(argv, *_, **__):
    if str(argv[0]) == "cmake":
        raise StopIteration
    if "apply" in argv:
        applied.append(Path(argv[-1]).name)


profile = json.loads((ROOT / "packaging/runners.json").read_text(encoding="utf-8"))["ggml_sdk"]["linux-x64-cpu"]
assert "-DGGML_OPENMP=OFF" in profile
with mock.patch.object(package_release, "run", patches_only), TemporaryDirectory() as cache:
    try:
        package_release.shared_ggml_sdk(profile, Path(cache), {"backend": "cpu", "platform": "linux-x64", "jobs": 1}, {}, None)
    except StopIteration:
        pass
assert "ggml_cpu_barrier_sleep.patch" in applied, applied

# The out-of-memory patch fails a graph on CUDA's own message, so a patch that raises any other one ends the runner again.
for patch in (ROOT / "tools").glob("*.patch"):
    assert not re.search(r"^\+.*\bggml_cuda_error\(", patch.read_text(encoding="utf-8", errors="replace"), re.M), \
        f"{patch.name}: raise out of memory with CUDA_CHECK(cudaErrorMemoryAllocation), not a message of its own"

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

# Two Windows runners share one copy of a library, but each keeps Microsoft's C++ runtime: System32 comes before PATH.
with TemporaryDirectory() as directory:
    runtime = Path(directory) / "runtime"
    for name in ("video", "video-cpu"):
        (runtime.parent / name).mkdir()
        for library in ("avcodec-63.dll", "MSVCP140.dll", "vcruntime140_1.dll"):
            (runtime.parent / name / library).write_bytes(library.encode())
    bundle_duplicate_windows_dlls(runtime, [("video", {}, "cuda"), ("video-cpu", {}, "cpu")])
    for name in ("video", "video-cpu"):
        kept = sorted(path.name for path in (runtime.parent / name).glob("*.dll"))
        assert kept == ["MSVCP140.dll", "vcruntime140_1.dll"], kept
        assert (runtime.parent / name / "shared-dlls.txt").read_text() == "1/avcodec-63.dll\n"
    assert (runtime / "dlls/1/avcodec-63.dll").is_file()

# A CPU runner, a CUDA runner and a runner whose binaries cannot be inspected keep distinct app-local CRT sets.
with TemporaryDirectory() as directory:
    root = Path(directory)
    runtime = root / "runtime"
    runtime.mkdir()
    vendor = runtime / "cublas64_13.dll"
    vendor.touch()
    names = ("concrt140.dll", "vcomp140.dll", "msvcp140.dll", "msvcp140_1.dll", "vcruntime140.dll")
    for runner in ("cpu", "cuda", "unknown"):
        local = root / runner
        local.mkdir()
        (local / "multimodal-server.exe").touch()
        (local / "plugin.dll").touch()
        for dll in names:
            (local / dll).write_bytes(b"x")

    def references(path, candidates):
        assert candidates == {"concrt140.dll", "vcomp140.dll"}
        if path.parent.name == "unknown":
            raise ValueError("unreadable DLL table")
        if path == vendor:
            return {"concrt140.dll"}
        if path.name == "multimodal-server.exe":
            return {"msvcp140.dll"}
        if path.name == "plugin.dll":
            return {"vcomp140.dll"}
        return set()

    with mock.patch("package_release.windows_dll_references", side_effect=references):
        runners = [("cpu", {}, "cpu"), ("cuda", {}, "cuda"), ("unknown", {}, "cpu")]
        assert prune_windows_runtime(runtime, runners, [vendor]) == 1
    assert not (root / "cpu/concrt140.dll").exists()
    assert (root / "cpu/msvcp140_1.dll").is_file()
    for runner in ("cuda", "unknown"):
        assert all((root / runner / dll).is_file() for dll in names)
