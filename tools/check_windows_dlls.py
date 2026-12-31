"""Fail if an unpacked Windows package imports a DLL that a clean Windows does not have.

Every DLL must come from the package itself or from Windows. A build machine has more in System32, such as Visual
Studio's libomp140.x86_64.dll, so a program that starts there can still fail on a user's PC. Unpack the CUDA archives into
one directory:
    python3 tools/check_windows_dlls.py DIRECTORY
"""

import mmap
from pathlib import Path
import re
import struct
import sys

# Part of every x64 Windows 10, 11 and Server 2022.
WINDOWS = re.compile(r"(?:(?:api|ext)-ms-win-.+|advapi32|bcrypt|bcryptprimitives|crypt32|dbghelp|gdi32|iphlpapi|kernel32"
                     r"|msvcrt|mswsock|ncrypt|ntdll|ole32|oleaut32|psapi|secur32|setupapi|shell32|shlwapi|user32|userenv"
                     r"|version|winmm|ws2_32)\.dll")


def imported_dlls(data):
    """The lower-case names in a 64-bit PE file's import and delay-load tables."""
    pe = struct.unpack_from("<I", data, 0x3C)[0]
    if data[pe:pe + 4] != b"PE\0\0" or struct.unpack_from("<H", data, pe + 24)[0] != 0x20B:
        raise ValueError("not a 64-bit PE file")
    count, optional = struct.unpack_from("<H12xH", data, pe + 6)
    sections = [struct.unpack_from("<4I", data, pe + 24 + optional + 40 * i + 8) for i in range(count)]

    def offset(address):
        return next(address - start + raw for size, start, raw_size, raw in sections
                    if start <= address < start + max(size, raw_size))

    names = []
    for directory, entry_size, name_field in ((1, 20, 12), (13, 32, 4)):
        table = struct.unpack_from("<I", data, pe + 24 + 112 + 8 * directory)[0]
        entry = offset(table) if table else None
        while entry is not None and (name := struct.unpack_from("<I", data, entry + name_field)[0]):
            start = offset(name)
            names.append(data[start:data.find(b"\0", start)].decode("ascii").lower())
            entry += entry_size
    return names


def windows_dll_references(path, candidates):
    """Imported DLL names and conservative matches for explicit loads and export forwarders."""
    with path.open("rb") as stream, mmap.mmap(stream.fileno(), 0, access=mmap.ACCESS_READ) as data:
        names = set(imported_dlls(data))
        for name in candidates - names:
            # Both export forwarders and LoadLibrary may name a module without its extension.
            stem = name.removesuffix(".dll")
            ascii_name = re.escape(stem.encode("ascii"))
            wide_name = re.escape(stem.encode("utf-16-le"))
            if re.search(ascii_name + b"|" + wide_name, data, re.IGNORECASE):
                names.add(name)
        return names


def check_windows_dlls(root):
    files = [path for path in sorted(root.rglob("*")) if path.suffix.lower() in (".dll", ".exe")]
    if not files:
        raise ValueError(f"no programs or DLLs under {root}")
    bundled = {path.name.lower() for path in files}
    problems = []
    for path in files:
        with path.open("rb") as stream, mmap.mmap(stream.fileno(), 0, access=mmap.ACCESS_READ) as data:
            problems += [f"{path.relative_to(root).as_posix()}: needs {name}, which neither the package nor Windows has"
                         for name in imported_dlls(data) if name not in bundled and not WINDOWS.fullmatch(name)]
    if problems:
        raise ValueError("\n".join([f"{len(problems)} missing DLLs", *problems[:40],
                                    "hint: install the DLL beside the runner, or link a library that the package has"]))
    return len(files)


if __name__ == "__main__":
    try:
        print(f"{check_windows_dlls(Path(sys.argv[1]))} programs and DLLs need nothing that Windows lacks")
    except (OSError, ValueError) as error:
        sys.exit(f"error: {error}")
