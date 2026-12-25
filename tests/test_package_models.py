"""Every catalog model runs from every release package, or the gap is written down here (issue #392)."""
import json
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
# The names a catalog uses in cpu_platforms and backend_platforms, by the start of the package's name.
SYSTEMS = {"linux-x64": "linux-x86_64", "linux-arm64": "linux-arm64", "macos-arm64": "darwin-arm64",
           "windows-x64": "windows", "android-arm64": "android-arm64"}


# Known gaps. Take a name out when the model runs there; the test fails until you do.
NOT_X86_LINUX = {"ast-audioset", "nemotron-3.5-asr-streaming", "chatterbox-turbo-clone", "indic-conformer-nemo-hi",
                 "qwen-image-2.1-turbo", "moonshine-streaming-tiny", "moonshine-streaming-small", "moonshine-streaming-medium",
                 "z-image-turbo", "nemotron-3-diarization", "wespeaker-resnet34-lm", "flux-2-klein-4b",
                 "gigaam-v3-e2e-rnnt", "gigaam-v3-e2e-ctc", "gigaam-v3-rnnt", "gigaam-v3-ctc", "gigaam-v4-rnnt",
                 "gigaam-v4-ctc", "gigaam-multilingual-v2-rnnt"}
ARM = NOT_X86_LINUX | {"kyutai", "vieneu-v3-turbo"}
WINDOWS = NOT_X86_LINUX - {"gigaam-v3-e2e-rnnt", "gigaam-v3-e2e-ctc", "gigaam-v3-rnnt", "gigaam-v3-ctc"} | {"ltx-2.5-dev", "qwen3-tts-base", "qwen3-tts-custom", "wan2.2-ti2v-5b"}
GAPS = {
    "linux-x64-cpu": set(), "linux-x64-cuda": set(), "linux-x64-rocm": set(),
    "linux-arm64-cpu": ARM | {"parakeet", "qwen3-asr"},
    "macos-arm64-metal": ARM - {"ast-audioset", "nemotron-3.5-asr-streaming", "gigaam-v3-e2e-rnnt"},
    "macos-arm64-cpu": ARM | {"cohere-transcribe-2.0", "cohere-transcribe-2.0-nano"},
    "windows-x64-cpu": WINDOWS,
    "windows-x64-cuda": WINDOWS | {"ltx-2.5-distilled"},
    "android-arm64": ARM - {"indic-conformer-nemo-hi", "ast-audioset", "nemotron-3.5-asr-streaming",
                             "gigaam-v3-e2e-rnnt"} | {"mithi"},
}


def gaps(packaging, catalog, platform):
    """Models made for the package's hardware that nothing in the package can run."""
    system = next(name for start, name in SYSTEMS.items() if platform.startswith(start))
    # A GPU package also carries its CPU package's engines.
    parts = {"cpu" if part.startswith("android") else part.rsplit("-", 1)[1]: packaging["platforms"][part]
             for part in (platform, packaging["cpu_fallbacks"].get(platform)) if part}

    def runs(model, precision):
        def allowed(backend):
            limits = precision.get("backend_platforms", {})
            only = precision.get("cpu_platforms") if backend == "cpu" else limits.get(backend)
            return not only or system in only

        backends = {backend for backend in precision["backends"] if allowed(backend)}
        name = precision.get("runner", model["runner"])
        # A GPU build of a runner also runs on the processor.
        return any(model["id"] in runners.get(name, {}).get("models", ()) and backends & {backend, "cpu"}
                   for backend, runners in parts.items())

    return {model["id"] for model in catalog
            if any(set(parts) & set(precision["backends"]) for precision in model["precisions"].values())
            and not any(runs(model, precision) for precision in model["precisions"].values())}


class PackageModelsTest(unittest.TestCase):
    def test_every_model_has_an_engine(self):
        packaging = json.loads((ROOT / "packaging" / "runners.json").read_text(encoding="utf-8"))
        catalog = [json.loads(path.read_text(encoding="utf-8")) for path in (ROOT / "models" / "catalog").glob("*.json")]
        self.assertEqual(set(packaging["platforms"]), set(GAPS))
        for platform in packaging["platforms"]:
            with self.subTest(platform=platform):
                self.assertEqual(gaps(packaging, catalog, platform), GAPS[platform])


if __name__ == "__main__":
    unittest.main()
