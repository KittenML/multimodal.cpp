"""Build the packaged speech.cpp ASR SDK against the release ggml SDK."""

import argparse
from pathlib import Path
import shutil
import subprocess


def build(prefix, ggml, source, directory, platform, backend, jobs, toolchain):
    tools = Path(__file__).resolve().parent
    revision = "d4b53e6091d28e0f127e718aec06eaa433f407dd"

    def run(*args):
        subprocess.run(args, check=True)

    run("git", "init", "-q", source)
    run("git", "-C", source, "fetch", "--depth=1", "https://github.com/nyosegawa/speech.cpp.git", revision)
    run("git", "-C", source, "-c", "core.autocrlf=false", "checkout", "--detach", "FETCH_HEAD")
    run("git", "-C", source, "apply", tools / "speech_shared_ggml.patch")
    if platform == "linux-x64" and backend == "cuda":
        for patch in ("parakeet_cuda_sdk.patch", "parakeet_buffered_tdt.patch"):
            run("git", "-C", source, "apply", tools / patch)
        reference = prefix / "share" / "speech.cpp" / "fastconformer"
        reference.mkdir(parents=True, exist_ok=True)
        for name in ("convert.py", "pins.py"):
            shutil.copy2(source / "reference" / "fastconformer" / name, reference)
    if platform == "macos-arm64" and backend == "cpu":
        run("git", "-C", source, "apply", tools / "speech_qwen_asr_apple_sgemm.patch")

    flags = ["-G", "Ninja", "-DCMAKE_BUILD_TYPE=Release"]
    target, glob = "libspeech.so", "libspeech.so*"
    out = directory
    if platform == "windows-x64":
        flags = ["-G", "Visual Studio 17 2022", "-A", "x64"]
        target = "speech"
        out = directory / "Release"
    elif platform == "macos-arm64":
        flags += ["-DCMAKE_OSX_ARCHITECTURES=arm64", "-DCMAKE_INSTALL_RPATH=@loader_path"]
        target, glob = "libspeech.dylib", "libspeech*.dylib"
    elif platform == "android-arm64":
        flags += [f"-DCMAKE_TOOLCHAIN_FILE={toolchain}"]

    run("cmake", "-S", source, "-B", directory, *flags,
        "-DSPEECH_INSTALLED_GGML=ON", f"-DCMAKE_PREFIX_PATH={ggml}",
        "-DSPEECH_NATIVE_FAMILIES=fastconformer;qwen3-asr;silero-vad;sortformer")
    run("cmake", "--build", directory, "--config", "Release", "--parallel", jobs, "--target", target)
    include = prefix / "include"
    lib = prefix / "lib"
    notices = prefix / "share" / "licenses" / "speech.cpp"
    for path in (include, lib, notices):
        path.mkdir(parents=True, exist_ok=True)
    shutil.copy2(source / "include" / "speech.h", include)
    shutil.copy2(source / "LICENSE", notices / "LICENSE")
    if platform == "windows-x64":
        shutil.copy2(out / "speech.lib", lib)
        bin_dir = prefix / "bin"
        bin_dir.mkdir(exist_ok=True)
        shutil.copy2(out / "speech.dll", bin_dir)
    else:
        for library in out.glob(glob):
            shutil.copy2(library, lib, follow_symlinks=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("prefix", "ggml", "source", "directory"):
        parser.add_argument(name, type=Path)
    parser.add_argument("platform")
    parser.add_argument("backend")
    parser.add_argument("jobs")
    parser.add_argument("--toolchain", type=Path)
    args = parser.parse_args()
    build(**vars(args))
