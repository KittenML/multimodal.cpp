"""Verify full release packages require a working CLI, while preview and runner-only builds may omit it."""

import argparse
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from types import ModuleType
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import package_release as release

HOSTS = {"linux-arm64": ("Linux", "aarch64"), "windows-x64": ("Windows", "AMD64"), "android-arm64": ("Linux", "x86_64")}


class WindowsOs:
    """package_release's view of os on Windows; pathlib keeps the real host's."""
    name = "nt"

    def __getattr__(self, attribute):
        return getattr(real_os, attribute)


real_os = release.os


def package(*, host="linux-arm64", sources=True, installs=True, reported="1.2.3", preview=False, runners=None, drop=False):
    """Run package() on a fake checkout; return the version checks made and whether an archive was written."""
    checks = []
    os_view = WindowsOs() if host == "windows-x64" else real_os
    cli_name = "multimodal.exe" if os_view.name == "nt" else "multimodal"
    key = host if host == "android-arm64" else f"{host}-cpu"

    def fake_run(command, env, log, **_):
        words = [str(word) for word in command]
        if "MultimodalCLI" in words and installs:
            cli = Path(words[words.index("--prefix") + 1]) / "bin" / cli_name
            cli.parent.mkdir(parents=True, exist_ok=True)
            cli.touch()
        with log.open("a", encoding="utf-8") as stream:
            stream.write("GNU Lesser General Public License\n V..... libopenh264 \n")

    def fake_version(command, **_):
        checks.append(command[1])
        return subprocess.CompletedProcess(command, 0, f"multimodal {reported}\n", "")

    def fake_bundle(stage, *_):
        if drop:
            (stage / "bin" / cli_name).unlink()

    android = ModuleType("package_android")
    android.prepare_dependencies = lambda *a: ("toolchain", "deps")
    android.prepare_runtimes = lambda *a: None
    android.llvm = lambda ndk: ndk
    android.bundle_release = fake_bundle

    with TemporaryDirectory(prefix="mm-release-cli-") as tmp:
        root = Path(tmp)
        (root / "packaging").mkdir()
        (root / "packaging/runners.json").write_text(json.dumps(
            {"platforms": {key: {"kokoro": {"configure": []}}}, "cpu_fallbacks": {}}))
        (root / "CMakePresets.json").write_text(json.dumps(
            {"configurePresets": [{"name": "rocm", "cacheVariables": {"CMAKE_HIP_ARCHITECTURES": "gfx"}}]}))
        (root / "LICENSE").touch()
        (root / "NOTICE").touch()
        if sources:
            (root / "tools/multimodal").mkdir(parents=True)
            (root / "tools/multimodal/main.cc").touch()
            (root / "models/catalog").mkdir(parents=True)
            (root / "models/catalog/a.json").touch()
        args = argparse.Namespace(version="1.2.3", platform=host, backend="cpu", output=root / "dist",
                                  preview=preview, runners=runners, assemble=None, export_runners=None)
        fakes = dict(ROOT=root, run=fake_run, bundle_release=fake_bundle, prepare_runtimes=lambda *a: None,
                     stage_iphone=lambda *a: None, build_runner=lambda *a: None,
                     write_runner_parts=lambda stage, before, built, archive, key: (
                         archive.parent.mkdir(parents=True, exist_ok=True), archive.touch()))
        with patch.multiple(release, os=os_view, **fakes), patch.object(release.subprocess, "run", fake_version), \
                patch.object(release.platform, "system", return_value=HOSTS[host][0]), \
                patch.object(release.platform, "machine", return_value=HOSTS[host][1]), \
                patch.dict(release.sys.modules, {"package_android": android}), \
                patch.dict(real_os.environ, {"SYSTEMROOT": tmp, "ANDROID_NDK": tmp}):
            release.package(args)
        return checks, any((root / "dist").glob("multimodal-*"))


def rejected(message, **options):
    try:
        package(**options)
    except ValueError as error:
        assert message in str(error), error
    else:
        raise AssertionError(f"accepted {options}")


assert package() == (["--version"], True)
assert package(host="windows-x64") == (["--version"], True)
assert package(host="android-arm64") == ([], True)  # phone binaries cannot run on the build host
rejected("missing bin/multimodal", installs=False)
rejected("missing bin/multimodal", installs=False, preview=True)  # preview excuses absent sources only
rejected("expected multimodal 1.2.3", reported="0.1.0")
rejected("CLI and model catalog are required", sources=False)
for host in HOSTS:  # bundling must not lose a built CLI
    rejected("missing bin/multimodal", host=host, drop=True)
for host in HOSTS:
    assert package(host=host, sources=False, preview=True) == ([], True)
assert package(runners="kokoro", sources=False, installs=False) == ([], False)

# Android binaries cannot run on the build host, so build_cli itself must notice a missing one.
with TemporaryDirectory(prefix="mm-release-android-") as tmp:
    args = argparse.Namespace(android=("toolchain", "deps"), backend="cpu", version="1.2.3", preview=False)
    with patch.object(release, "run", lambda *a, **k: None):
        try:
            release.build_cli(args, {}, Path(tmp), Path(tmp) / "stage", {"CMAKE_BUILD_PARALLEL_LEVEL": "1"})
        except ValueError as error:
            assert "missing bin/multimodal" in str(error), error
        else:
            raise AssertionError("Android package without a CLI was accepted")
print("release CLI checks passed")
