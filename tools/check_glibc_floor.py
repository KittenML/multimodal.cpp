"""Fail if an unpacked Linux package needs more than its oldest supported system provides.

Every ELF file may require only glibc versions up to the floor, and every other library (and version of it) must come
from the package itself:  python3 tools/check_glibc_floor.py DIRECTORY [FLOOR]
"""

import os
from pathlib import Path
import re
import subprocess
import sys

# glibc's own libraries, and its dynamic loader: the only ones a package may take from the system.
GLIBC = re.compile(r"(?:ld-linux.*|lib(?:c|m|mvec|pthread|dl|rt|resolv|util|anl))\.so\.\d+")


def version_tuple(text):
    return tuple(int(part) for part in text.split("."))


def read_elf(path):
    """One file's needed libraries, the (library, version) pairs it requires and the versions it defines."""
    text = subprocess.check_output(["readelf", "-W", "-d", "-V", path], text=True, env=dict(os.environ, LC_ALL="C"))
    needed, required, defined, section, library = [], [], set(), "", ""
    for line in text.splitlines():
        if line.startswith("Version "):
            section = line.split()[1]  # "symbols", "definition" or "needs"
        elif match := re.search(r"\(NEEDED\).*\[(.+)\]", line):
            needed.append(match[1])
        elif section == "needs" and (match := re.search(r"File: (\S+)", line)):
            library = match[1]
        elif match := re.search(r"Name: (\S+)", line):
            if section == "needs":
                required.append((library, match[1]))
            elif section == "definition":
                defined.add(match[1])
    return needed, required, defined


def check_glibc_floor(root, floor):
    root = root.resolve()
    files = {}  # the package's ELF files, each read once however many links name it
    bundled = {}  # file or link name -> the paths in the package that have it
    for path in sorted(root.rglob("*")):
        real = path.resolve()
        if not real.is_file() or not real.is_relative_to(root):  # a link out of the package bundles nothing
            continue
        if real not in files:
            with real.open("rb") as stream:
                if stream.read(4) != b"\x7fELF":
                    continue
            files[real] = read_elf(real)
        bundled.setdefault(path.name, []).append(path)
    if not files:
        raise ValueError(f"no ELF files under {root}")
    problems = []
    for path, (needed, required, _) in files.items():
        name = path.relative_to(root).as_posix()
        problems += [f"{name}: needs {library}, which the package does not bundle"
                     for library in needed if not GLIBC.fullmatch(library) and library not in bundled]
        for library, version in required:
            if GLIBC.fullmatch(library):
                number = re.fullmatch(r"GLIBC_([\d.]+)", version)
                # DT_RELR relocations have a marker version instead of a number; glibc provides it from 2.36.
                newest = version_tuple(number[1]) if number else (2, 36) if version == "GLIBC_ABI_DT_RELR" else None
                if newest is None or newest > version_tuple(floor):
                    problems.append(f"{name}: needs {version} from {library}, newer than glibc {floor}")
            elif library in bundled:
                copies = [p for p in bundled[library] if p.parent == path.parent] or bundled[library]
                if not all(version in files[copy.resolve()][2] for copy in copies):
                    problems.append(f"{name}: needs {version}, which the bundled {library} lacks")
    if problems:
        shown = "\n".join(problems[:40])
        raise ValueError(f"{len(problems)} requirements above the glibc {floor} floor\n{shown}\n"
                         "hint: build in the release's Debian 12 image (docs/build.md)")
    return len(files)


if __name__ == "__main__":
    try:
        floor = sys.argv[2] if len(sys.argv) > 2 else "2.36"
        print(f"{check_glibc_floor(Path(sys.argv[1]), floor)} ELF files run on glibc {floor}")
    except (OSError, ValueError, subprocess.CalledProcessError) as error:
        sys.exit(f"error: {error}")
