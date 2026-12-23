"""Check that a --kitten package offers the KittenML models its runners can run, and no other model."""

import json
from pathlib import Path
import shutil
import sys
from tempfile import TemporaryDirectory

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from package_release import KITTEN_RUNNERS, ROOT, prune_catalog


platforms = json.loads((ROOT / "packaging/runners.json").read_text(encoding="utf-8"))["platforms"]
kitten = {path.stem for path in (ROOT / "models/catalog").glob("kitten-*.json")}
# The full-size Kitten TTS 2 runs on the CPU through a runner that serves other models too, so a CPU package lacks it.
for platform, absent in (("linux-x64-cpu", {"kitten-tts-2-gguf"}), ("linux-x64-cuda", set())):
    runners = [(name, recipe, "cpu") for name, recipe in platforms[platform].items() if name in KITTEN_RUNNERS]
    with TemporaryDirectory(prefix="mm-kitten-package-") as tmp:
        catalog = Path(tmp) / "share/multimodal/catalog"
        shutil.copytree(ROOT / "models/catalog", catalog)
        prune_catalog(Path(tmp), runners)
        kept = {path.stem for path in catalog.glob("*.json")}
    assert kept == kitten - absent, (platform, sorted(kept))
