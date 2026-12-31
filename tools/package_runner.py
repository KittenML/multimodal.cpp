"""Install SDK libraries and relocate their references to the runner directory."""

import os
from pathlib import Path
import platform
import re
import shutil
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]


def output(*command):
    return subprocess.check_output(command, text=True, stderr=subprocess.STDOUT)


def shared_library(path):
    return re.search(r"\.so(?:\.[0-9.]+)?$|\.dylib$|\.dll$", path.name, re.IGNORECASE)


def copy_library(source, destination):
    target = destination / source.name
    if target.exists():
        return
    if source.is_symlink() and source.resolve().parent == source.parent.resolve():
        resolved = source.resolve()
        copy_library(resolved, destination)
        target.symlink_to(resolved.name)
    else:
        shutil.copy2(source, target)
        target.chmod(target.stat().st_mode | 0o200)


def relocate_linux(destination, names):
    strip = os.environ.get("MM_PACKAGE_STRIP")
    for binary in names:
        if strip:  # before patchelf: llvm-strip misplaces the segments of a file patchelf has grown
            subprocess.run([strip, "--strip-unneeded", binary], check=True)
        for needed in output("patchelf", "--print-needed", binary).splitlines():
            basename = Path(needed).name
            if needed != basename and (destination / basename).exists():
                subprocess.run(["patchelf", "--replace-needed", needed, basename, binary], check=True)
        subprocess.run(["patchelf", "--force-rpath", "--set-rpath", "$ORIGIN", binary], check=True)


def relocate_macos(destination, names):
    for binary in names:
        command = ["install_name_tool"]
        if shared_library(binary):
            command += ["-id", "@rpath/" + binary.name]
        for line in output("otool", "-L", binary).splitlines()[1:]:
            needed = line.strip().split(" (", 1)[0]
            basename = Path(needed).name
            target = destination / basename
            if target.exists() and target.resolve() != binary.resolve():
                if needed == "@rpath/" + basename and destination == binary.parent:
                    continue
                replacement = "@loader_path/" + os.path.relpath(target, binary.parent)
                if needed != replacement:
                    command += ["-change", needed, replacement]
        if len(command) > 1:
            subprocess.run([*command, binary], check=True)
            subprocess.run(["codesign", "--force", "--sign", "-", binary], check=True,
                           stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


# The CPU backends of the shared ggml that Kitten ASR ships: none with AVX-512. Its mel spectrogram runs on the CPU, and
# AVX-512 adds in another order than the AVX2 ggml it was built with, which changes transcripts.
KITTEN_ASR_CPU_BACKENDS = ("x64", "sse42", "sandybridge", "ivybridge", "piledriver", "haswell", "alderlake")


def install_sdk(destination, build_bin, sdk_dirs):
    system = platform.system()
    for sdk in sdk_dirs:
        if not sdk.is_dir():
            raise ValueError(f"SDK prefix does not exist: {sdk}")
        for subdir in ("lib", "lib64", "bin"):
            for library in sorted((sdk / subdir).glob("*")):
                # Nor does it use BLAS: the shared ggml's BLAS backend would only add to every start
                backend = library.name.removeprefix("lib").split(".")[0]  # libggml-cpu-x.so, ggml-cpu-x.dll
                if destination.name.removesuffix("-cpu") == "kitten-asr" and (backend == "ggml-blas" or backend.startswith("ggml-cpu-")
                                                         and backend[len("ggml-cpu-"):] not in KITTEN_ASR_CPU_BACKENDS):
                    continue
                if library.is_file() and shared_library(library):
                    copy_library(library, destination)
        notices = sdk / "share" / "licenses"
        if notices.is_dir():
            shutil.copytree(notices, destination / "licenses", dirs_exist_ok=True)
        for notice_name in ("LICENSE", "LICENSE.txt", "NOTICE", "ThirdPartyNotices.txt", "SOURCE"):
            notice = sdk / notice_name
            if notice.is_file():
                target = destination / "licenses" / sdk.name
                target.mkdir(parents=True, exist_ok=True)
                shutil.copy2(notice, target / notice_name)
    notices = destination / "licenses"
    if any((destination / binary).is_file() for binary in ("kokoro-g2p", "kokoro-g2p.exe")):
        audio = notices / "audio.cpp"
        audio.mkdir(parents=True, exist_ok=True)
        shutil.copy2(ROOT / "models/kokoro/frontend/third_party/audiocpp/LICENSE", audio / "LICENSE")
    if system == "Windows":
        for library in sorted(build_bin.glob("*.dll")):
            copy_library(library, destination)
        return
    for library, component, files in (
        ("libsherpa-onnx-c-api.so*", "sherpa-onnx", ("LICENSE",)),
        ("libonnxruntime.so*", "onnxruntime", ("LICENSE", "ThirdPartyNotices.txt")),
        ("libspeech.so*", "speech.cpp", ("LICENSE",)),
    ):
        if destination.name in ("gguf-asr", "gguf-asr-cpu") and any(destination.glob(library)):
            for name in files:
                notice = notices / component / name
                if not notice.is_file() or notice.stat().st_size == 0:
                    raise ValueError(f"missing license notice for {library}: {notice}")
    binaries = sorted(
        p for p in destination.iterdir()
        if p.is_file() and not p.is_symlink() and (shared_library(p) or os.access(p, os.X_OK))
    )
    if system == "Linux":
        relocate_linux(destination, binaries)
    elif system == "Darwin":
        relocate_macos(destination, binaries)


if __name__ == "__main__":
    try:
        install_sdk(Path(sys.argv[1]), Path(sys.argv[2]), [Path(item) for item in sys.argv[3].split(";") if item])
    except (OSError, ValueError, subprocess.CalledProcessError) as error:
        detail = getattr(error, "output", "") or str(error)
        sys.exit(f"error: could not install runner libraries\nhint: {detail.strip()}")
