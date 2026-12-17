"""Check that every release recipe builds Cohere Transcribe's ggml with the speed flags of docs/build.md.

The release archives and a source build from docs/build.md must run the same CPU, CUDA, ROCm and Metal kernels. Each
package's cohere-asr recipe in packaging/runners.json (and the iPhone app's ggml in packaging/ios/build_ios.sh) is
compared with the ggml configure command the build guide gives for that platform. Release archives always build ggml
with GGML_NATIVE=OFF, because they must run on every CPU of their platform, not only on the build machine.
"""

import argparse
import json
from pathlib import Path
import re
import shlex
import sys

# ggml options that change which kernels run, with ggml's default when a command leaves them out.
SPEED_DEFAULTS = {
    "GGML_LLAMAFILE": "OFF",
    "GGML_CPU_ALL_VARIANTS": "OFF",
    "GGML_BACKEND_DL": "OFF",
    "GGML_OPENMP": "ON",
    "GGML_CUDA": "OFF",
    "GGML_CUDA_GRAPHS": "OFF",
    "GGML_HIP": "OFF",
    "GGML_METAL": None,  # ON on Apple platforms, OFF elsewhere
    "CMAKE_C_COMPILER": "",
    "CMAKE_CXX_COMPILER": "",
}
# The three options the build guide's GPU and Apple sentences replace.
CPU_VARIANT_OPTIONS = "-DGGML_NATIVE=OFF -DGGML_CPU_ALL_VARIANTS=ON -DGGML_BACKEND_DL=ON"


def cache_flags(arguments):
    """-DNAME=VALUE arguments as {NAME: VALUE}."""
    flags = {}
    for argument in arguments:
        match = re.fullmatch(r"-D([A-Za-z0-9_]+)(?::[A-Z]+)?=(.*)", argument)
        if match:
            flags[match[1]] = match[2]
    return flags


def code_spans(text):
    return re.findall(r"`([^`]+)`", text)


def guide_flags(root):
    """The ggml configure flags docs/build.md gives for each platform, keyed by a short platform name."""
    text = (root / "docs/build.md").read_text(encoding="utf-8")
    section = text[text.index("### Cohere Transcribe\n"):]
    section = section[:section.index("\n### ", 1)]
    commands = re.search(r"```sh\n(.*?)```", section, re.S)[1].replace("\\\n", " ")
    configure = next(line for line in commands.splitlines() if line.startswith("cmake -S build/ggml-source"))
    base = shlex.split(configure)
    if CPU_VARIANT_OPTIONS not in configure:
        raise AssertionError(f"the Linux ggml command no longer contains {CPU_VARIANT_OPTIONS}")
    paragraph = next(block for block in section.split("\n\n") if block.startswith("For an NVIDIA GPU"))

    def sentence(prefix):
        found = [part for part in re.split(r"(?<=\.) (?=[A-Z])", paragraph) if part.startswith(prefix)]
        if len(found) != 1:
            raise AssertionError(f"docs/build.md: expected one sentence starting {prefix!r}")
        return found[0]

    def replaced(span):
        kept = [argument for argument in base if argument not in CPU_VARIANT_OPTIONS.split()]
        return kept + shlex.split(span)

    nvidia = sentence("For an NVIDIA GPU")
    if code_spans(nvidia)[0] != CPU_VARIANT_OPTIONS:
        raise AssertionError("the NVIDIA sentence no longer replaces the three CPU variant options")
    amd = sentence("For an AMD GPU")
    apple = sentence("On Apple silicon")
    if "replace the same three options" not in apple:
        raise AssertionError("the Apple silicon sentence no longer replaces the three CPU variant options")
    arm = sentence("On Linux Arm64")
    windows = sentence("Configure ggml with")
    return {
        "linux": cache_flags(base),
        "linux-arm64": cache_flags(base + shlex.split(next(span for span in code_spans(arm) if "-D" in span))),
        "cuda": cache_flags(replaced(code_spans(nvidia)[1])),
        "rocm": cache_flags(replaced(code_spans(amd)[0])),
        "metal": cache_flags(replaced(next(span for span in code_spans(apple) if "GGML_METAL" in span))),
        "windows": cache_flags(shlex.split(code_spans(windows)[0])),
        "windows-cuda": cache_flags([argument for argument in shlex.split(code_spans(windows)[0])
                                     if argument not in CPU_VARIANT_OPTIONS.split()]
                                    + shlex.split(code_spans(nvidia)[1])),
    }


# Release package -> the build guide's platform it must match.
PACKAGES = {
    "linux-x64-cpu": "linux",
    "linux-arm64-cpu": "linux-arm64",
    "linux-x64-cuda": "cuda",
    "linux-x64-rocm": "rocm",
    "macos-arm64-metal": "metal",
    "windows-x64-cpu": "windows",
    "windows-x64-cuda": "windows-cuda",
    # docs/build.md builds the Android package with tools/package_release.sh, so it has no command of its own. The
    # runner picks ggml CPU variants at run time only on Linux and Windows (models/cohere_asr/CMakeLists.txt), and
    # Android runners use one Arm target without OpenMP; every other speed flag follows the Linux command.
    "android-arm64": "linux",
}
PACKAGE_EXCEPTIONS = {
    "android-arm64": {"GGML_CPU_ALL_VARIANTS": "OFF", "GGML_BACKEND_DL": "OFF", "GGML_OPENMP": "OFF"},
}


def speed_flags(flags, apple):
    values = {}
    for name, default in SPEED_DEFAULTS.items():
        if default is None:
            default = "ON" if apple else "OFF"
        values[name] = flags.get(name, default)
    return values


def ggml_configure(recipe):
    steps = [step for step in recipe["sdk"] if step[:2] == ["cmake", "-S"] and "ggml" in step[2]]
    if len(steps) != 1:
        raise AssertionError("expected one ggml configure step")
    return cache_flags(steps[0])


def ios_flags(root):
    """The iPhone app's Cohere ggml flags: the shared CPU=(...) array plus the cohere-asr configure line."""
    text = (root / "packaging/ios/build_ios.sh").read_text(encoding="utf-8")
    shared = re.search(r"^CPU=\((.*?)\)$", text, re.S | re.M)[1]
    route = text[text.index("\ncohere-asr)\n"):]
    route = route[:route.index(";;")]
    configure = re.search(r'cmake -S "\$S/cohere-ggml".*?(?<!\\)\n', route, re.S)[0].replace("\\\n", " ")
    if '"${CPU[@]}"' not in configure:
        raise AssertionError("the iPhone Cohere ggml no longer uses the shared CPU flags")
    return cache_flags(shlex.split(shared) + shlex.split(configure.replace('"${CPU[@]}"', "")))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    root = parser.parse_args().root
    guide = guide_flags(root)
    platforms = json.loads((root / "packaging/runners.json").read_text(encoding="utf-8"))["platforms"]
    errors = []
    for package, recipes in platforms.items():
        if "cohere-asr" not in recipes:
            continue
        if package not in PACKAGES:
            errors.append(f"{package}: cohere-asr has no build guide platform in this test")
            continue
        apple = package.startswith("macos")
        flags = ggml_configure(recipes["cohere-asr"])
        if flags.get("GGML_NATIVE") != "OFF":
            errors.append(f"{package}: release ggml must set GGML_NATIVE=OFF to run on every CPU")
        expected = speed_flags(guide[PACKAGES[package]], apple) | PACKAGE_EXCEPTIONS.get(package, {})
        actual = speed_flags(flags, apple)
        for name in SPEED_DEFAULTS:
            if expected[name] != actual[name]:
                errors.append(f"{package}: {name}={actual[name]} in packaging/runners.json, "
                              f"{expected[name]} in docs/build.md")
    for package in PACKAGES:
        if "cohere-asr" not in platforms.get(package, {}):
            errors.append(f"{package}: the release does not package cohere-asr")
    if any(recipe.get("cohere-asr", {}).get("iphone") is False for recipe in platforms.values()):
        errors.append("cohere-asr is left out of the release iPhone runner app")
    # The iPhone app: the Apple silicon flags, built static (iOS apps load no ggml modules) for one Arm target.
    expected = speed_flags(guide["metal"], True)
    actual = speed_flags(ios_flags(root), True)
    for name in SPEED_DEFAULTS:
        if expected[name] != actual[name]:
            errors.append(f"ios: {name}={actual[name]} in packaging/ios/build_ios.sh, {expected[name]} in docs/build.md")
    if errors:
        sys.exit("Cohere release recipes and docs/build.md disagree:\n  " + "\n  ".join(errors))
    print(f"Cohere ggml flags match docs/build.md for {len(PACKAGES)} packages and the iPhone app")


if __name__ == "__main__":
    main()
