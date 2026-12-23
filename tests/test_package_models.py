"""Every catalog model has an engine in every release package, or the gap is written down here (issue #392)."""
import json
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CLONE_AND_HINDI = {"chatterbox-turbo-clone", "indic-conformer-nemo-hi"}
NOT_X86_LINUX = {"ast-audioset", "nemotron-3.5-asr-streaming"} | CLONE_AND_HINDI
WINDOWS = NOT_X86_LINUX | {"ltx-2.5-dev", "qwen3-tts-base", "qwen3-tts-custom", "wan2.2-ti2v-5b"}
# Known gaps. Take a name out when its engine ships; the test fails until you do.
GAPS = {
    "linux-arm64-cpu": NOT_X86_LINUX | {"kyutai", "parakeet", "qwen3-asr"},
    "macos-arm64-metal": NOT_X86_LINUX | {"kyutai"},
    "macos-arm64-cpu": NOT_X86_LINUX | {"kyutai", "cohere-transcribe-2.0", "cohere-transcribe-2.0-nano"},
    "windows-x64-cpu": WINDOWS,
    "windows-x64-cuda": WINDOWS | {"ltx-2.5-distilled"},
    "android-arm64": {"ast-audioset", "nemotron-3.5-asr-streaming", "chatterbox-turbo-clone", "kyutai", "mithi"},
}


class PackageModelsTest(unittest.TestCase):
    def test_every_model_has_an_engine(self):
        packaging = json.loads((ROOT / "packaging" / "runners.json").read_text(encoding="utf-8"))
        catalog = [json.loads(path.read_text(encoding="utf-8")) for path in (ROOT / "models" / "catalog").glob("*.json")]
        for platform in packaging["platforms"]:
            # A GPU package also carries its CPU package's engines.
            parts = [part for part in (platform, packaging["cpu_fallbacks"].get(platform)) if part]
            built = {model for part in parts for runner in packaging["platforms"][part].values()
                     for model in runner["models"]}
            backends = {"cpu" if part.startswith("android") else part.rsplit("-", 1)[1] for part in parts}
            needed = {model["id"] for model in catalog
                      if any(backends & set(precision["backends"]) for precision in model["precisions"].values())}
            with self.subTest(platform=platform):
                self.assertEqual(needed - built, GAPS.get(platform, set()))


if __name__ == "__main__":
    unittest.main()
