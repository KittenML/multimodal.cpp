"""Check the ggml inventory against the packaged runner recipes."""
import json
import re
import unittest
from collections import Counter
from copy import deepcopy
from pathlib import Path
from posixpath import normpath

ROOT = Path(__file__).resolve().parents[1]
GGML = "https://github.com/ggml-org/ggml.git"
PARENTS = {
    GGML,
    "https://github.com/0xShug0/audio.cpp.git",
    "https://github.com/ggml-org/llama.cpp.git",
    "https://github.com/ggml-org/whisper.cpp.git",
    "https://github.com/nyosegawa/speech.cpp.git",
    "https://github.com/ServeurpersoCom/qwentts.cpp.git",
}
NON_GGML_FETCHES = {
    "https://github.com/google/sentencepiece.git",
    "https://github.com/pnnbao97/sea-g2p.git",
    "https://github.com/simd-everywhere/simde.git",
}
SDK_SCRIPTS = {
    "build_edge_wan_sdk.sh",
    "build_flux_cuda_sdk.sh",
    "build_ggml_tts_sdk.sh",
    "build_kitten_asr_sdk.sh",
    "build_nemo_asr_rocm_sdk.sh",
    "build_parakeet_cuda_sdk.sh",
    "build_qwen_tts_sdk.sh",
    "build_speech_bf16_cpu_sdk.sh",
    "build_turbo_clone_sdk.sh",
    "build_edge_wan_sdk.ps1",
}


def recipe_bindings(platforms):
    bindings = []
    for platform, recipes in platforms.items():
        for runner, recipe in recipes.items():
            consumer = f"{platform}/{runner}"
            commands = recipe.get("sdk", [])
            if runner == "indic" and platform != "windows-x64-cpu":
                prefixes = [x for x in recipe.get("configure", []) if x.startswith("-DCMAKE_PREFIX_PATH=")]
                if len(prefixes) != 1 or prefixes[0].split("=", 1)[1].split(";")[0] != "${sdk}/ggml":
                    raise ValueError(f"{consumer}: unapproved Indic SDK prefix")
            remotes = {}
            fetched = {}
            checked_out = set()
            configured = set()
            for command in commands:
                if command and command[0] == "git" and "clone" in command[1:]:
                    raise ValueError(f"{consumer}: untracked SDK clone")
                if command[:2] == ["git", "-C"]:
                    directory = normpath(command[2])
                    args = command[3:]
                    if args[:2] == ["remote", "add"]:
                        remotes[directory, args[-2]] = args[-1]
                    elif args[:1] == ["fetch"]:
                        source, revision = args[-2:]
                        source = remotes.get((directory, source), source)
                        if source not in PARENTS and source not in NON_GGML_FETCHES:
                            raise ValueError(f"{consumer}: unapproved SDK fetch origin {source}")
                        if directory in fetched:
                            raise ValueError(f"duplicate recipes fetch: {consumer} {directory}")
                        fetched[directory] = (source, revision)
                    elif args[:1] == ["reset"]:
                        checked_out.discard(directory)
                    elif "checkout" in args:
                        checked_out.discard(directory)
                        if args[-2:] == ["--detach", "FETCH_HEAD"] and directory in fetched:
                            checked_out.add(directory)
                elif command[:2] == ["git", "fetch"]:
                    raise ValueError(f"{consumer}: SDK fetch has no checkout directory: {command}")
                if command[:2] == ["cmake", "-S"]:
                    directories = [normpath(command[2])]
                    # The in-tree Kitten ASR SDK builds its fetched llama.cpp subdirectory.
                    directories.extend(
                        normpath(arg.split("=", 1)[1]) for arg in command[3:]
                        if arg.startswith("-DKASR_LLAMA_DIR=")
                    )
                    for directory in directories:
                        if directory in fetched or directory.startswith("${downloads}/"):
                            if directory not in checked_out:
                                raise ValueError(f"{consumer}: CMake source {directory} has no pinned checkout")
                            configured.add(directory)
                            if runner == "indic" and fetched[directory][0] == GGML:
                                prefixes = [arg for arg in command if arg.startswith("-DCMAKE_INSTALL_PREFIX=")]
                                if prefixes != ["-DCMAKE_INSTALL_PREFIX=${sdk}/ggml"]:
                                    raise ValueError(f"{consumer}: unapproved Indic SDK install prefix")
                for script in SDK_SCRIPTS:
                    # Also handles bash -c wrappers where the script is passed
                    # as an argument after the command string.
                    if f"tools/{script}" in command:
                        bindings.append((consumer, "sdk", f"tools/{script}", None))

            for directory, (source, revision) in fetched.items():
                if source in NON_GGML_FETCHES:
                    continue
                if directory not in configured:
                    raise ValueError(f"{consumer}: pinned checkout {directory} is not a CMake source")
                role = "ggml" if source == GGML else "parent"
                bindings.append((consumer, role, source, revision))

    platform = "windows-x64-cpu"
    recipes = platforms.get(platform, {})
    indic = recipes.get("indic", {})
    sdk = "${downloads}/../../image/sdk"
    if (sdk in indic.get("sdk_dirs", [])
            and f"-DCMAKE_PREFIX_PATH={sdk}" in indic.get("configure", [])):
        for consumer, role, source, revision in list(bindings):
            if consumer == f"{platform}/image" and role == "ggml":
                bindings.append((f"{platform}/indic", "image-sdk", source, revision))
    return bindings


def script_bindings():
    bindings = []
    pin_pattern = r"(?m)^\$?(\w*(?:revision|pin))\s*=\s*['\"]?([a-f0-9]{40})\b"
    for script in sorted(SDK_SCRIPTS):
        path = f"tools/{script}"
        contents = (ROOT / path).read_text(encoding="utf-8")
        sources = set(re.findall(r"https://github\.com/[\w./-]+\.git\b", contents))
        for name, revision in re.findall(pin_pattern, contents, re.IGNORECASE):
            # In these SDK builders each tracked parent pin has a single Git
            # source. The ggml pin can instead describe the parent's submodule.
            if len(sources) != 1:
                raise ValueError(f"{path}: expected one Git source, found {sorted(sources)}")
            source, = sources
            if name.lower().replace("_", "") == "ggmlrevision":
                source = {
                    "https://github.com/THU-MIG/edge-dit.cpp.git": "https://github.com/THU-MIG/ggml.git",
                    "https://github.com/ServeurpersoCom/qwentts.cpp.git": "https://github.com/ServeurpersoCom/ggml.git",
                    "https://github.com/nyosegawa/speech.cpp.git": "https://github.com/nyosegawa/ggml.git",
                }.get(source, source)
            bindings.append((path, name, source, revision))

    path = "packaging/ios/build_ios.sh"
    contents = (ROOT / path).read_text(encoding="utf-8")
    for source, revision, checkout in re.findall(
        r'(?m)^\s*clone (https://\S+) (\S+) "\$S/([^"]+)"', contents
    ):
        if source in PARENTS or source.endswith("/ggml.git"):
            role = "ggml" if source.endswith("/ggml.git") else "parent"
            bindings.append((f"ios/{checkout}", role, source, revision))
    for script, destination in re.findall(
        r'"\$repo/tools/([^"]+)" "\$([^"]+)"', contents
    ):
        if script in SDK_SCRIPTS:
            bindings.append((f"ios/{destination}", "sdk", f"tools/{script}", None))
    return bindings


def validate(manifest, actual):
    expected = []
    targets = []
    for pin in manifest["pins"]:
        source, revision, role = (pin[key] for key in ("source", "revision", "role"))
        if role != "sdk" and not re.fullmatch(r"[a-f0-9]{40}", revision or ""):
            raise ValueError(f"{source}: expected a full revision")
        if pin.get("target") is True:
            if source != GGML or role != "ggml":
                raise ValueError("the target must pin upstream ggml directly")
            targets.append(revision)
        expected.extend((consumer, role, source, revision) for consumer in pin["consumers"])
    if len(targets) != 1:
        raise ValueError("expected exactly one ggml target")

    for label, rows in (("manifest", expected), ("recipes", actual)):
        duplicates = [row for row, count in Counter(row[:3] for row in rows).items() if count > 1]
        if duplicates:
            raise ValueError(f"duplicate {label} bindings: {duplicates}")

    missing = Counter(expected) - Counter(actual)
    unexpected = Counter(actual) - Counter(expected)
    if missing or unexpected:
        raise ValueError(f"missing bindings: {list(missing)}\nunexpected bindings: {list(unexpected)}")


class GgmlPinTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.manifest = json.loads((ROOT / "config/ggml_pins.json").read_text(encoding="utf-8"))
        cls.platforms = json.loads((ROOT / "packaging/runners.json").read_text(encoding="utf-8"))["platforms"]
        cls.scripts = script_bindings()

    def check(self, platforms):
        validate(self.manifest, recipe_bindings(platforms) + self.scripts)

    def test_pinned_inventory(self):
        self.check(self.platforms)

    def test_target_cardinality(self):
        manifest = deepcopy(self.manifest)
        target, = [pin for pin in manifest["pins"] if pin.get("target")]
        actual = recipe_bindings(self.platforms) + self.scripts
        del target["target"]
        with self.assertRaisesRegex(ValueError, "exactly one"):
            validate(manifest, actual)
        target["target"] = True
        other = next(pin for pin in manifest["pins"] if pin["role"] == "ggml" and pin is not target)
        other["target"] = True
        with self.assertRaisesRegex(ValueError, "exactly one"):
            validate(manifest, actual)

    def test_changed_fetch(self):
        for change in ("foreign source", "unknown revision", "swapped pins", "duplicate", "missing"):
            with self.subTest(change=change):
                platforms = deepcopy(self.platforms)
                recipes = platforms["linux-x64-cpu"]
                sdk = recipes["indic"]["sdk"]
                fetch = next(command for command in sdk if "fetch" in command)
                image = next(command for command in recipes["image"]["sdk"] if "fetch" in command)
                if change == "foreign source":
                    fetch[-2] = "https://example.com/ggml.git"
                elif change == "unknown revision":
                    fetch[-1] = "0" * 40
                elif change == "swapped pins":
                    fetch[-1], image[-1] = image[-1], fetch[-1]
                elif change == "duplicate":
                    sdk.append(fetch)
                else:
                    sdk.remove(fetch)
                with self.assertRaisesRegex(
                    ValueError, "missing bindings|duplicate recipes|unapproved SDK fetch|no pinned checkout"
                ):
                    self.check(platforms)

    def test_unexpected_binding(self):
        platforms = deepcopy(self.platforms)
        recipes = platforms["linux-x64-cpu"]
        recipes["kokoro"]["sdk"] = deepcopy(recipes["indic"]["sdk"])
        with self.assertRaisesRegex(ValueError, "unexpected bindings:.*linux-x64-cpu/kokoro"):
            self.check(platforms)

    def test_indic_cmake_source(self):
        platforms = deepcopy(self.platforms)
        sdk = platforms["linux-x64-cpu"]["indic"]["sdk"]
        configure = next(command for command in sdk if command[:2] == ["cmake", "-S"])
        configure[2] = configure[2].replace("indic-ggml", "other-ggml")
        with self.assertRaisesRegex(ValueError, "linux-x64-cpu/indic.*other-ggml"):
            self.check(platforms)
        self.check(self.platforms)

    def test_kokoro_unapproved_fetch(self):
        platforms = deepcopy(self.platforms)
        recipes = platforms["linux-x64-cpu"]
        recipes["kokoro"]["sdk"] = deepcopy(recipes["indic"]["sdk"])
        fetch = next(command for command in recipes["kokoro"]["sdk"] if "fetch" in command)
        fetch[-2] = "https://example.com/ggml-fork.git"
        with self.assertRaisesRegex(ValueError, "linux-x64-cpu/kokoro.*example.com/ggml-fork"):
            self.check(platforms)
        self.check(self.platforms)

    def test_untracked_source_mutations(self):
        for mutation in ("prefix", "clone", "reset"):
            with self.subTest(mutation=mutation):
                platforms = deepcopy(self.platforms)
                recipe = platforms["linux-x64-cpu"]["indic"]
                if mutation == "prefix":
                    recipe["configure"] = [x.replace("${sdk}/ggml", "${sdk}/other") for x in recipe["configure"]]
                elif mutation == "clone":
                    platforms["linux-x64-cpu"]["kokoro"]["sdk"] = [["git", "clone", "https://example.com/ggml.git", "${downloads}/other"]]
                else:
                    sdk = recipe["sdk"]
                    index = next(i for i, x in enumerate(sdk) if x[:2] == ["cmake", "-S"])
                    sdk.insert(index, ["git", "-C", "${downloads}/indic-ggml-${backend}", "reset", "--hard", "HEAD~1"])
                with self.assertRaises(ValueError):
                    self.check(platforms)

    def test_submodule_provenance(self):
        expected = {
            "tools/build_edge_wan_sdk.sh": "https://github.com/THU-MIG/ggml.git",
            "tools/build_edge_wan_sdk.ps1": "https://github.com/THU-MIG/ggml.git",
            "tools/build_qwen_tts_sdk.sh": "https://github.com/ServeurpersoCom/ggml.git",
            "tools/build_parakeet_cuda_sdk.sh": "https://github.com/nyosegawa/ggml.git",
            "tools/build_speech_bf16_cpu_sdk.sh": "https://github.com/nyosegawa/ggml.git",
        }
        for consumer, source in expected.items():
            self.assertTrue(any(c == consumer and role.lower().replace("_", "") == "ggmlrevision" and s == source
                                for c, role, s, revision in self.scripts))

    def test_duplicate_manifest_binding(self):
        manifest = deepcopy(self.manifest)
        pin = manifest["pins"][0]
        pin["consumers"].append(pin["consumers"][0])
        with self.assertRaisesRegex(ValueError, "duplicate manifest bindings"):
            validate(manifest, recipe_bindings(self.platforms) + self.scripts)

    def test_indirect_provider(self):
        platforms = deepcopy(self.platforms)
        recipes = platforms["windows-x64-cpu"]
        fetch = next(command for command in recipes["image"]["sdk"] if "fetch" in command)
        fetch[-1] = "0" * 40
        with self.assertRaisesRegex(ValueError, "windows-x64-cpu/indic.*image-sdk"):
            self.check(platforms)


if __name__ == "__main__":
    unittest.main()
