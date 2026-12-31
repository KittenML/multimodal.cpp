"""Share exact FFmpeg DLLs from bin with the Windows video runner."""

import re
from pathlib import Path

from package_runtime import sha256_stream


MSVC_RUNTIME_DLL = re.compile(
    r"^(?:concrt140|msvcp140(?:_[a-z0-9_]+)?|vcomp140|vcruntime140(?:_[a-z0-9_]+)?)\.dll$",
    re.IGNORECASE,
)
SHARED_BIN_DLL = re.compile(r"^[A-Za-z0-9_][A-Za-z0-9._+-]*\.dll$", re.IGNORECASE)


def bundle_video_ffmpeg_from_bin(stage, runners):
    """Remove byte-identical video-runner DLL copies when bin already has the same library.

    The bin copy stays beside ffmpeg.exe. The per-runner manifest tells the launcher to add bin to
    the child process PATH, and tells install.ps1 to recreate the original per-runner path as a
    hard link (or a copy where hard links are unavailable).
    """
    root = Path(stage)
    bin_dir = root / "bin"
    if not bin_dir.is_dir():
        return

    def dlls(directory):
        return sorted(path for path in directory.iterdir()
                      if path.name.casefold().endswith(".dll") and path.is_file())

    bin_libraries = {
        path.name.casefold(): path
        for path in dlls(bin_dir)
        if (not path.is_symlink() and SHARED_BIN_DLL.fullmatch(path.name) and
            not MSVC_RUNTIME_DLL.fullmatch(path.name))
    }
    if not bin_libraries:
        return

    runner_root = root / "libexec" / "multimodal"
    for name, _, _ in runners:
        if name not in ("video", "video-cpu", "wan", "wan-cpu"):
            continue
        directory = runner_root / name
        if not directory.is_dir():
            raise ValueError(f"the {name} runner directory is missing from the Windows package")

        manifest_path = directory / "shared-dlls.txt"
        entries = set(manifest_path.read_text(encoding="ascii").splitlines()) if manifest_path.is_file() else set()
        changed = False
        for library in dlls(directory):
            if MSVC_RUNTIME_DLL.fullmatch(library.name):
                continue
            bundled = bin_libraries.get(library.name.casefold())
            if bundled is None or library.stat().st_size != bundled.stat().st_size:
                continue
            with library.open("rb") as left, bundled.open("rb") as right:
                if sha256_stream(left) != sha256_stream(right):
                    continue
            library.unlink()
            entries.add(f"bin/{bundled.name}")
            changed = True

        if changed:
            manifest_path.write_text("\n".join(sorted(entries)) + "\n", encoding="ascii")
