#!/usr/bin/env python3
"""Copy the licence files of the Rust crates and standard library that a static library links.

    cargo_notices.py Cargo.toml DESTINATION [--target TRIPLE] [cargo feature flags]
"""
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

NOTICE_NAMES = ("LICENSE*", "LICENCE*", "license*", "COPYING*", "NOTICE*", "UNLICENSE*")
SOURCE_SUFFIXES = (".rs", ".py", ".c", ".h", ".cpp")


def linked_packages(metadata):
    """The packages the root package links: normal dependencies, without compile-time macro crates."""
    nodes = {node["id"]: node for node in metadata["resolve"]["nodes"]}
    macros = {package["id"] for package in metadata["packages"]
              if any("proc-macro" in target["kind"] for target in package["targets"])}
    found, queue = set(), [metadata["resolve"]["root"]]
    while queue:
        for dependency in nodes[queue.pop()]["deps"]:
            crate = dependency["pkg"]
            if crate not in found | macros and any(kind["kind"] is None for kind in dependency["dep_kinds"]):
                found.add(crate)
                queue.append(crate)
    return sorted((package for package in metadata["packages"] if package["id"] in found),
                  key=lambda package: (package["name"], package["version"]))


def main(manifest, destination, *flags):
    cargo, rustc = os.environ.get("CARGO", "cargo"), os.environ.get("RUSTC", "rustc")
    flags = list(flags)
    if "--target" in flags:
        at = flags.index("--target")
        target = flags[at + 1]
        del flags[at:at + 2]
    else:
        version = subprocess.check_output([rustc, "-vV"], text=True)
        target = next(line.split()[1] for line in version.splitlines() if line.startswith("host:"))
    metadata = json.loads(subprocess.check_output(
        [cargo, "metadata", "--format-version", "1", "--manifest-path", manifest, "--filter-platform", target, *flags]))
    destination = Path(destination)
    for package in linked_packages(metadata):
        source = Path(package["manifest_path"]).parent
        folder = destination / f"{package['name']}-{package['version']}"
        folder.mkdir(parents=True, exist_ok=True)
        # At any depth: a crate that carries C sources or data tables keeps their notices beside them.
        notices = {path for name in NOTICE_NAMES for path in source.rglob(name)
                   if path.is_file() and path.suffix not in SOURCE_SUFFIXES}
        for notice in notices:
            target = folder / notice.relative_to(source)
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(notice, target)
        if not notices:  # the crate ships no licence file: record what its manifest declares
            (folder / "LICENSE.txt").write_text(
                f"{package['name']} {package['version']}\nLicence: {package['license']}\n"
                f"Source: {package.get('repository') or 'https://crates.io/crates/' + package['name']}\n",
                encoding="utf-8")
    documents = Path(subprocess.check_output([rustc, "--print", "sysroot"], text=True).strip()) / "share" / "doc" / "rust"
    standard = destination / "rust-std"
    standard.mkdir(parents=True, exist_ok=True)
    for name in ("COPYRIGHT-library.html", "COPYRIGHT", "LICENSE-APACHE", "LICENSE-MIT"):
        if (documents / name).is_file():
            shutil.copyfile(documents / name, standard / name)
    if (documents / "licenses").is_dir():
        shutil.copytree(documents / "licenses", standard / "licenses", dirs_exist_ok=True)
    if not any(standard.iterdir()):
        raise SystemExit(f"error: no Rust standard library notices under {documents}\n"
                         "hint: build with a rustup toolchain")


if __name__ == "__main__":
    main(*sys.argv[1:])
