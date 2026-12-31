"""Every catalog model and precision runs from every release package, or the gap is written down (issue #392)."""
import json
import re
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
from package_release import ios_runners

# The iPhone is not a package in packaging/runners.json: one app, built by packaging/ios/build_ios.sh.
IPHONE = "ios-arm64"
# The app does not request extended-virtual-addressing: an iPhone 17 Pro could not map a 7.34 GB file (the largest it
# loaded is 5.08 GB).
IPHONE_MAP_LIMIT = 7_300_000_000
# Precisions these rules would let the app run that an iPhone 17 Pro could not, or never loaded: see GAPS.
IPHONE_FAILED = {("cohere-transcribe-2.0", "bf16"), ("wan2.2-ti2v-5b", "q4_k"), ("wan2.2-ti2v-5b", "q8_0")}
# The names a catalog uses in cpu_platforms and backend_platforms, by the start of the package's name.
SYSTEMS = {"linux-x64": "linux-x86_64", "linux-arm64": "linux-arm64", "macos-arm64": "darwin-arm64",
           "windows-x64": "windows", "android-arm64": "android-arm64"}


# Known gaps (issue #392): (package, model, precision), one per line with its reason. Delete your own lines when they run
# there; the test fails until you do. Keep the blank lines: they let pull requests delete neighbouring entries without a
# conflict. NOT RUN means that nobody has seen it finish or fail there.
GAPS = {
    # Real-ESRGAN is not packaged for the iPhone yet.
    ("ios-arm64", "real-esrgan-x4plus", "f16"),  # no iPhone has run it (#1216)
    ("ios-arm64", "real-esrgan-x4plus", "f32"),  # no iPhone has run it (#1216)
    ("ios-arm64", "real-esrnet-x4plus", "f16"),  # no iPhone has run it (#1216)
    ("ios-arm64", "real-esrnet-x4plus", "f32"),  # no iPhone has run it (#1216)
    ("ios-arm64", "real-esrgan-x4plus-anime", "f16"),  # no iPhone has run it (#1216)
    ("ios-arm64", "real-esrgan-x4plus-anime", "f32"),  # no iPhone has run it (#1216)
    ("ios-arm64", "real-esrgan-x2plus", "f16"),  # no iPhone has run it (#1216)
    ("ios-arm64", "real-esrgan-x2plus", "f32"),  # no iPhone has run it (#1216)
    ("ios-arm64", "real-esr-animevideov3", "f16"),  # no iPhone has run it (#1216)
    ("ios-arm64", "real-esr-animevideov3", "f32"),  # no iPhone has run it (#1216)
    ("ios-arm64", "real-esr-general-x4v3", "f16"),  # no iPhone has run it (#1216)
    ("ios-arm64", "real-esr-general-x4v3", "f32"),  # no iPhone has run it (#1216)
    ("linux-x64-cpu", "ast-audioset", "q8_0"),  # the engine sometimes crashes there (#451)












    ("macos-arm64-metal", "flux-2-klein-4b", "f32"),  # Metal ran out of memory on a 16 GB Mac



    ("macos-arm64-metal", "ltx-2.5-distilled", "bf16"),  # the Metal engine is built without the distilled sampler
    ("macos-arm64-metal", "ltx-2.5-distilled", "q8_0"),  # the Metal engine is built without the distilled sampler





    ("macos-arm64-metal", "qwen-image-2.1-turbo", "f32"),  # NOT RUN on a Mac







    ("macos-arm64-cpu", "flux-2-klein-4b", "f32"),  # NOT RUN to the end: swap filled the disk of a 16 GB Mac



    ("macos-arm64-cpu", "ltx-2.5-distilled", "bf16"),  # NOT RUN: the test Mac had no room for its files
    ("macos-arm64-cpu", "ltx-2.5-distilled", "q8_0"),  # NOT RUN: the test Mac had no room for its files






    ("macos-arm64-cpu", "qwen-image-2.1-turbo", "f32"),  # NOT RUN on a Mac
    ("macos-arm64-cpu", "qwen-image-2.1-turbo", "bf16"),  # a 16 GB Mac ran out of memory while loading
    ("macos-arm64-cpu", "qwen-image-2.1-turbo", "f16"),  # NOT RUN to the end: swap filled the disk of a 16 GB Mac



    ("macos-arm64-cpu", "z-image-turbo", "f32"),  # NOT RUN to the end: swap filled the disk of a 16 GB Mac

    ("windows-x64-cpu", "ast-audioset", "q8_0"),  # the engine sometimes crashes on x86-64 CPUs (#451)




    ("android-arm64", "flux-2-klein-4b", "f32"),  # a 16 GB phone ran out of memory
    ("android-arm64", "flux-2-klein-4b", "bf16"),  # no picture in 30 minutes, then out of memory, on 16 GB phones
    ("android-arm64", "flux-2-klein-4b", "fp8"),  # no picture in 20 minutes on a 16 GB phone
    ("android-arm64", "flux-2-klein-4b", "nvfp4"),  # a 16 GB phone ran out of memory


    ("android-arm64", "ltx-2.5-distilled", "bf16"),  # a 16 GB phone ran out of memory
    ("android-arm64", "ltx-2.5-distilled", "q8_0"),  # a 16 GB phone ran out of memory








    ("android-arm64", "z-image-turbo", "bf16"),  # a 16 GB phone ran out of memory
    ("android-arm64", "z-image-turbo", "f32"),  # a 16 GB phone ran out of memory
    ("android-arm64", "z-image-turbo", "f16"),  # a 16 GB phone ran out of memory
    ("android-arm64", "z-image-turbo", "q8_0"),  # a 16 GB phone ran out of memory

    # ios-arm64 is the iPhone app. Measured on an iPhone 17 Pro (iOS 26.3.1) with a test app without Apple's
    # increased memory limit (3376 MiB per app). The CLI's signing asks for the increased limit, so a memory failure
    # here may not happen for a user. "CLI:" is the CLI's rule for `multimodal pull --device iphone`; NOT RUN means
    # the precision was never loaded on a phone.





    ("ios-arm64", "chatterbox-turbo-clone", "f32"),  # CLI: is not available on iPhone Metal
    ("ios-arm64", "chatterbox-turbo-clone", "bf16"),  # CLI: is not available on iPhone Metal
    ("ios-arm64", "chatterbox-turbo-clone", "f16"),  # CLI: is not available on iPhone Metal

    ("ios-arm64", "vieneu-v3-turbo", "int8"),  # CLI: runs on CPU only on linux-x86_64, windows
    ("ios-arm64", "vieneu-v3-turbo", "bf16"),  # CLI: is not available on iPhone CPU

    ("ios-arm64", "kyutai", "bf16"),  # CLI: runs on CPU only on linux-x86_64, windows

    ("ios-arm64", "mithi", "f32"),  # CLI: runs on CPU only on linux-x86_64, linux-arm64, darwin-arm64, windows

    ("ios-arm64", "breeze", "f32"),  # NOT RUN: copying its 14.65 GB file failed (Mercury error 1000)
    ("ios-arm64", "breeze", "bf16"),  # not enough memory or address space to map or read the 7.34 GB file
    ("ios-arm64", "breeze", "f16"),  # not enough memory or address space to map or read the 9.43 GB file

    ("ios-arm64", "drama", "iq3_xxs"),  # not enough memory or address space to map or read the 10.46 GB file

    ("ios-arm64", "ideogram-4.6-dev", "bf16"),  # the 15.15 GB text encoder is above the 7.3 GB an app can map
    ("ios-arm64", "ideogram-4.6-dev", "fp8"),  # the 15.15 GB text encoder is above the 7.3 GB an app can map
    ("ios-arm64", "ideogram-4.6-dev", "q8_0"),  # the 15.15 GB text encoder is above the 7.3 GB an app can map
    ("ios-arm64", "ideogram-4.6-dev", "q4_k"),  # could not map the q4_k text encoder (5.16 GB) beside the transformer (5.65 GB)

    ("ios-arm64", "cohere-transcribe-2.0", "bf16"),  # cannot allocate Cohere weights

    ("ios-arm64", "flux-2-klein-4b", "f32"),  # CLI: is not available on iPhone CPU
    ("ios-arm64", "flux-2-klein-4b", "bf16"),  # CLI: runs on CPU only on linux-x86_64
    ("ios-arm64", "flux-2-klein-4b", "f16"),  # CLI: is not available on iPhone CPU
    ("ios-arm64", "flux-2-klein-4b", "fp8"),  # CLI: is not available on iPhone CPU
    ("ios-arm64", "flux-2-klein-4b", "nvfp4"),  # CLI: is not available on iPhone CPU
    ("ios-arm64", "flux-2-klein-4b", "q8_0"),  # CLI: runs on CPU only on linux-x86_64
    ("ios-arm64", "flux-2-klein-4b", "q6_k"),  # CLI: is not available on iPhone CPU
    ("ios-arm64", "flux-2-klein-4b", "q5_k"),  # CLI: is not available on iPhone CPU
    ("ios-arm64", "flux-2-klein-4b", "q5_1"),  # CLI: is not available on iPhone CPU
    ("ios-arm64", "flux-2-klein-4b", "q5_0"),  # CLI: is not available on iPhone CPU
    ("ios-arm64", "flux-2-klein-4b", "q4_k"),  # CLI: is not available on iPhone CPU
    ("ios-arm64", "flux-2-klein-4b", "q4_1"),  # CLI: is not available on iPhone CPU
    ("ios-arm64", "flux-2-klein-4b", "q4_0"),  # CLI: is not available on iPhone CPU
    ("ios-arm64", "flux-2-klein-4b", "q3_k"),  # CLI: is not available on iPhone CPU
    ("ios-arm64", "flux-2-klein-4b", "q2_k"),  # CLI: is not available on iPhone CPU

    ("ios-arm64", "flux-3-image-klein", "f32"),  # CLI: does not run on the iPhone (use q4_k or q8_0)
    ("ios-arm64", "flux-3-image-klein", "bf16"),  # CLI: does not run on the iPhone (use q4_k or q8_0)
    ("ios-arm64", "flux-3-image-klein", "f16"),  # CLI: does not run on the iPhone (use q4_k or q8_0)
    ("ios-arm64", "flux-3-image-klein", "q8_0"),  # NOT RUN: needs the 8.05 GB file q4_k could not map
    ("ios-arm64", "flux-3-image-klein", "q4_k"),  # could not map the 8.05 GB text encoder

    ("ios-arm64", "ltx-2.5-dev", "f32"),  # CLI: does not run on the iPhone (use q4_k)
    ("ios-arm64", "ltx-2.5-dev", "bf16"),  # CLI: does not run on the iPhone (use q4_k)
    ("ios-arm64", "ltx-2.5-dev", "f16"),  # CLI: does not run on the iPhone (use q4_k)
    ("ios-arm64", "ltx-2.5-dev", "q8_0"),  # CLI: does not run on the iPhone (use q4_k)
    ("ios-arm64", "ltx-2.5-dev", "q4_k"),  # NOT RUN: 26.3 GB in all, the test host had 19 GB free
    ("ios-arm64", "ltx-2.5-distilled", "bf16"),  # CLI: needs an NVIDIA GPU
    ("ios-arm64", "ltx-2.5-distilled", "q8_0"),  # CLI: needs an NVIDIA GPU

    ("ios-arm64", "minimax-h3-image", "f32"),  # CLI: does not run on the iPhone (converted on a computer)
    ("ios-arm64", "minimax-h3-image", "bf16"),  # CLI: does not run on the iPhone (converted on a computer)
    ("ios-arm64", "minimax-h3-image", "f16"),  # CLI: does not run on the iPhone (converted on a computer)
    ("ios-arm64", "minimax-h3-image", "q8_0"),  # CLI: does not run on the iPhone (converted on a computer)
    ("ios-arm64", "minimax-h3-image", "q4_k"),  # CLI: does not run on the iPhone (converted on a computer)

    ("ios-arm64", "qwen-image-2.1", "f32"),  # CLI: does not run on the iPhone (use q4_k or q8_0)
    ("ios-arm64", "qwen-image-2.1", "bf16"),  # CLI: does not run on the iPhone (use q4_k or q8_0)
    ("ios-arm64", "qwen-image-2.1", "f16"),  # CLI: does not run on the iPhone (use q4_k or q8_0)
    ("ios-arm64", "qwen-image-2.1", "q8_0"),  # NOT RUN: 26.5 GB in all, the test host had 19 GB free
    ("ios-arm64", "qwen-image-2.1", "q4_k"),  # NOT RUN: 22.9 GB in all, the test host had 19 GB free

    ("ios-arm64", "qwen-image-2.1-turbo", "f32"),  # CLI: runs on CPU only on linux-x86_64
    ("ios-arm64", "qwen-image-2.1-turbo", "bf16"),  # CLI: runs on CPU only on linux-x86_64
    ("ios-arm64", "qwen-image-2.1-turbo", "f16"),  # CLI: runs on CPU only on linux-x86_64
    ("ios-arm64", "qwen-image-2.1-turbo", "q8_0"),  # CLI: runs on CPU only on linux-x86_64
    ("ios-arm64", "qwen-image-2.1-turbo", "q4_k"),  # CLI: runs on CPU only on linux-x86_64

    ("ios-arm64", "qwen3-tts-base-1.7b", "f32"),  # its 7.72 GB talker is over IPHONE_MAP_LIMIT (owner, 29 Dec 2026)
    ("ios-arm64", "qwen3-tts-design-1.7b", "f32"),  # its 7.67 GB talker is over IPHONE_MAP_LIMIT (owner, 29 Dec 2026)

    ("ios-arm64", "wan2.1-t2v-1.3b", "mixed"),  # NOT RUN: no iPhone route for the wan runner
    ("ios-arm64", "wan2.1-t2v-1.3b", "bf16"),  # NOT RUN: no iPhone route for the wan runner
    ("ios-arm64", "wan2.1-t2v-1.3b", "f16"),  # NOT RUN: no iPhone route for the wan runner
    ("ios-arm64", "wan2.1-t2v-1.3b", "f32"),  # NOT RUN: no iPhone route for the wan runner
    ("ios-arm64", "wan2.1-t2v-1.3b", "q8_0"),  # NOT RUN: no iPhone route for the wan runner
    ("ios-arm64", "wan2.1-t2v-1.3b", "q4_k"),  # NOT RUN: no iPhone route for the wan runner

    ("ios-arm64", "wan2.2-ti2v-5b", "mixed"),  # CLI: does not run on the iPhone
    ("ios-arm64", "wan2.2-ti2v-5b", "bf16"),  # NOT RUN: 22.8 GB in all, the test host had 19 GB free
    ("ios-arm64", "wan2.2-ti2v-5b", "f16"),  # NOT RUN: 22.8 GB in all, the test host had 19 GB free
    ("ios-arm64", "wan2.2-ti2v-5b", "f32"),  # NOT RUN: 43.4 GB in all, the test host had 19 GB free
    ("ios-arm64", "wan2.2-ti2v-5b", "q8_0"),  # NOT RUN: not tried after q4_k could not allocate
    ("ios-arm64", "wan2.2-ti2v-5b", "q4_k"),  # Metal buffer of 2975 MiB failed to allocate, then the app crashed

    ("ios-arm64", "z-image-turbo", "bf16"),  # CLI: runs on CPU only on linux-x86_64
    ("ios-arm64", "z-image-turbo", "f32"),  # CLI: runs on CPU only on linux-x86_64

    ("ios-arm64", "ace-step-1.5", "f32"),  # a 9 GB transformer and a 7 GB planner do not fit a phone
    ("ios-arm64", "z-image-turbo", "f16"),  # CLI: runs on CPU only on linux-x86_64
    ("ios-arm64", "z-image-turbo", "q8_0"),  # CLI: runs on CPU only on linux-x86_64
    ("ios-arm64", "z-image-turbo", "q4_k"),  # CLI: runs on CPU only on linux-x86_64

    ("linux-arm64-cpu", "ace-step-1.5", "f32"),  # NOT RUN: not built or run there (#1215)
    ("linux-arm64-cpu", "ace-step-1.5", "bf16"),  # NOT RUN: not built or run there (#1215)
    ("linux-arm64-cpu", "ace-step-1.5", "f16"),  # NOT RUN: not built or run there (#1215)
    ("linux-arm64-cpu", "ace-step-1.5", "q8_0"),  # NOT RUN: not built or run there (#1215)

    ("macos-arm64-metal", "ace-step-1.5", "f32"),  # NOT RUN: not built or run there (#1215)
    ("macos-arm64-metal", "ace-step-1.5", "bf16"),  # NOT RUN: not built or run there (#1215)
    ("macos-arm64-metal", "ace-step-1.5", "f16"),  # NOT RUN: not built or run there (#1215)
    ("macos-arm64-metal", "ace-step-1.5", "q8_0"),  # NOT RUN: not built or run there (#1215)

    ("macos-arm64-cpu", "ace-step-1.5", "f32"),  # NOT RUN: not built or run there (#1215)
    ("macos-arm64-cpu", "ace-step-1.5", "bf16"),  # NOT RUN: not built or run there (#1215)
    ("macos-arm64-cpu", "ace-step-1.5", "f16"),  # NOT RUN: not built or run there (#1215)
    ("macos-arm64-cpu", "ace-step-1.5", "q8_0"),  # NOT RUN: not built or run there (#1215)

    ("windows-x64-cpu", "ace-step-1.5", "f32"),  # NOT RUN: not built or run there (#1215)
    ("windows-x64-cpu", "ace-step-1.5", "bf16"),  # NOT RUN: not built or run there (#1215)
    ("windows-x64-cpu", "ace-step-1.5", "f16"),  # NOT RUN: not built or run there (#1215)
    ("windows-x64-cpu", "ace-step-1.5", "q8_0"),  # NOT RUN: not built or run there (#1215)

    ("windows-x64-cuda", "ace-step-1.5", "f32"),  # NOT RUN: not built or run there (#1215)
    ("windows-x64-cuda", "ace-step-1.5", "bf16"),  # NOT RUN: not built or run there (#1215)
    ("windows-x64-cuda", "ace-step-1.5", "f16"),  # NOT RUN: not built or run there (#1215)
    ("windows-x64-cuda", "ace-step-1.5", "q8_0"),  # NOT RUN: not built or run there (#1215)

    ("android-arm64", "ace-step-1.5", "f32"),  # NOT RUN: not built or run there (#1215)
    ("android-arm64", "ace-step-1.5", "bf16"),  # NOT RUN: not built or run there (#1215)
    ("android-arm64", "ace-step-1.5", "f16"),  # NOT RUN: not built or run there (#1215)
    ("android-arm64", "ace-step-1.5", "q8_0"),  # NOT RUN: not built or run there (#1215)

    ("ios-arm64", "ace-step-1.5", "bf16"),  # NOT RUN: not built or run there (#1215)
    ("ios-arm64", "ace-step-1.5", "f16"),  # NOT RUN: not built or run there (#1215)
    ("ios-arm64", "ace-step-1.5", "q8_0"),  # NOT RUN: not built or run there (#1215)
}


def gaps(packaging, catalog, platform):
    """(model, precision) pairs that nothing in the package can run."""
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
        # A GPU build also runs on the processor, but the CLI takes the runner's CPU build when the package has one.
        return any(model["id"] in runners.get(name, {}).get("models", ())
                   and backends & ({backend} if backend != "cpu" and name in parts.get("cpu", {}) else {backend, "cpu"})
                   for backend, runners in parts.items())

    return {(model["id"], tag) for model in catalog
            for tag, precision in model["precisions"].items() if not runs(model, precision)}


def iphone_gaps(packaging, catalog, sizes, script):
    """The pairs the iPhone app cannot run, by its build script and the rules of `multimodal --device iphone`."""
    profiles = packaging["platforms"]
    # The app carries the engines of the Mac packages, with the models those list for each.
    models = {name: set() for name, _, _ in ios_runners(profiles)}
    for platform in ("macos-arm64-metal", "macos-arm64-cpu"):
        for name, recipe in profiles[platform].items():
            models.get(name, set()).update(recipe["models"])
    # The iOS indic engine serves the Hindi NeMo model too, which the Mac packages do not list yet.
    models["indic"].add("indic-conformer-nemo-hi")
    # build_ios.sh adds voice cloning to the turbo engine with a patch.
    patches = re.search(r"MM_IOS_GGML_TTS_PATCHES:-([^}]*)\}", script)
    if "turbo-clone" in patches.group(1).split():
        models["turbo"].add("chatterbox-turbo-clone")

    def backends(precision):
        limits = {"cpu": precision.get("cpu_platforms"), **precision.get("backend_platforms", {})}
        return {backend for backend in precision["backends"] if not limits.get(backend) or IPHONE in limits[backend]}

    def runs(model, precision):
        if model["id"] not in models.get(precision.get("runner", model["runner"]), ()):
            return False
        if model.get("source") == "convert" or precision.get("source") == "convert":
            return False  # converted on a computer, and only release files reach the phone
        if any(sizes[name] >= IPHONE_MAP_LIMIT for name in precision["files"]):
            return False
        if "metal" in backends(precision):
            return True
        # The CLI refuses a CPU precision of a model that also runs on the GPU.
        return "cpu" in backends(precision) and not any(
            "metal" in backends(other) for other in model["precisions"].values())

    return {(model["id"], tag) for model in catalog
            for tag, precision in model["precisions"].items() if not runs(model, precision)}


class PackageModelsTest(unittest.TestCase):
    def test_every_gap_gives_its_reason(self):
        lines = Path(__file__).read_text(encoding="utf-8").splitlines()
        self.assertEqual([line for line in lines if line.startswith('    ("') and "),  # " not in line], [])

    def test_every_precision_has_an_engine(self):
        packaging = json.loads((ROOT / "packaging" / "runners.json").read_text(encoding="utf-8"))
        catalog = [json.loads(path.read_text(encoding="utf-8")) for path in (ROOT / "models" / "catalog").glob("*.json")]
        self.assertLessEqual({platform for platform, _, _ in GAPS}, {*packaging["platforms"], IPHONE})
        sizes = json.loads((ROOT / "tools" / "gguf-release.json").read_text(encoding="utf-8"))["sizes"]
        script = (ROOT / "packaging" / "ios" / "build_ios.sh").read_text(encoding="utf-8")
        for platform in (*packaging["platforms"], IPHONE):
            with self.subTest(platform=platform):
                listed = {(model, precision) for package, model, precision in GAPS if package == platform}
                found = (iphone_gaps(packaging, catalog, sizes, script) | IPHONE_FAILED if platform == IPHONE
                         else gaps(packaging, catalog, platform))
                self.assertEqual(found, listed)


if __name__ == "__main__":
    unittest.main()
