"""Check that a --kitten package offers the KittenML models and precisions its runners can run, and no others."""

import json
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from package_release import KITTEN_RUNNERS, ROOT, archive_release, prune_catalog


platforms = json.loads((ROOT / "packaging/runners.json").read_text(encoding="utf-8"))["platforms"]
kitten = {path.stem for path in (ROOT / "models/catalog").glob("kitten-*.json")}
# The full-size Kitten TTS 2 runs on the CPU through a runner that serves other models too, so a CPU package lacks it.
for platform, absent in (("linux-x64-cpu", {"kitten-tts-2-gguf"}), ("linux-x64-cuda", set())):
    runners = [(name, recipe, "cpu") for name, recipe in platforms[platform].items() if name in KITTEN_RUNNERS]
    with TemporaryDirectory(prefix="mm-kitten-package-") as tmp:
        catalog = Path(tmp) / "share/multimodal/catalog"
        shutil.copytree(ROOT / "models/catalog", catalog)
        prune_catalog(Path(tmp), runners)
        kept = {path.stem: json.loads(path.read_text(encoding="utf-8")) for path in catalog.glob("*.json")}
    assert set(kept) == kitten - absent, (platform, sorted(kept))
    if "kitten-tts-2-gguf" in kept:  # q8_0 needs the runner that serves other models; only ternary is packaged
        assert list(kept["kitten-tts-2-gguf"]["precisions"]) == ["ternary"]

# An x86-64 CPU archive goes through xz's x86 filter; a GPU one and an ARM64 one (Ubuntu 22.04 could not unpack it) do
# not. All unpack to what went in.
if shutil.which("xz"):
    content = bytes(range(256)) * 100
    for name, backend, filtered in (("multimodal-linux-x64-cpu", "cpu", True), ("multimodal-linux-x64-cuda", "cuda", False),
                                    ("multimodal-linux-arm64-cpu", "cpu", False)):
        with TemporaryDirectory(prefix="mm-archive-") as tmp:
            stage, output, unpacked = (Path(tmp) / part for part in ("stage", "out", "unpacked"))
            (stage / "bin").mkdir(parents=True)
            output.mkdir()
            (stage / "bin/multimodal").write_bytes(content)
            xz = archive_release(output, name, stage, False, backend, 2)[1]
            listing = subprocess.run(["xz", "-lvv", xz], capture_output=True, text=True, check=True).stdout
            assert ("--x86" in listing) == filtered, (name, listing)
            shutil.unpack_archive(xz, unpacked)
            assert (unpacked / "bin/multimodal").read_bytes() == content, name
