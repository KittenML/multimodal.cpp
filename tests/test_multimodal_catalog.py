#!/usr/bin/env python3
"""Check catalog integrity and compare runner configs to the legacy pack writers."""

import argparse
import json
import math
import os
from pathlib import Path
import platform
import re
import subprocess
import sys
from tempfile import TemporaryDirectory
from unittest.mock import patch

# Platform names the CLI reports (tools/multimodal/catalog.cc cpu_platform()).
PLATFORMS = {"linux-x86_64", "linux-arm64", "darwin-arm64", "windows", "android-arm64", "ios-arm64", "other"}


def read_json(path):
    def unique_object(pairs):
        result = {}
        for key, value in pairs:
            if key in result:
                raise ValueError(f"{path}: duplicate JSON key {key!r}")
            result[key] = value
        return result

    return json.loads(path.read_text(encoding="utf-8"), object_pairs_hook=unique_object)


def check_memory_peak(model, tag, target, peak):
    gb = peak["memory_gb"]
    if (type(gb) not in (int, float) or not math.isfinite(gb) or gb <= 0
            or peak["memory_gb_source"] not in ("measured", "estimate")):
        raise ValueError(f"{model}:{tag}: invalid {target} memory peak or source")
    least = peak.get("minimum_gb", gb)
    if type(least) not in (int, float) or not 0 < least <= gb:
        raise ValueError(f"{model}:{tag}: invalid {target} minimum_gb")


def check_kitten_voices(manifests, root):
    """The GGUF runner refuses a voice that its own list lacks, so that list and the catalog's must agree."""
    source = (root / "models/ggml_tts/plugin.cc").read_text()
    listed = re.search(r"kitten_voices\{(.*?)\};", source, re.S)
    names = re.findall(r'"(\w+)"', listed[1]) if listed else []
    for tag, precision in manifests["kitten-tts-2-gguf"]["precisions"].items():
        if sorted(names) != sorted(precision.get("voices", [])) or names[:1] != ["Bruno"]:
            raise ValueError(f"kitten-tts-2-gguf:{tag}: the catalog's voices differ from the ggml_tts plugin's")


def check_tinyasr_packs(manifest, root):
    """The engine picks a language's file from its own table (models/tinyasr/packs.h): the catalog must download the
    same file for the same language."""
    text = (root / "models/tinyasr/packs.h").read_text(encoding="utf-8")
    packs = {name: codes.split() for name, codes in re.findall(r'\{"([a-z-]+)", "([^"]*)"\},', text)}
    without = {tag: " ".join(re.findall(r'"([^"]*)"', re.search(rf"{name} =(.*?);", text, re.S)[1])).split()
               for tag, name in (("int4", "kNoInt4"), ("q4_k", "kNoQ4K"))}
    listed = manifest["params"]["language"]["values"]
    if unknown := sorted(set(listed) - {code for codes in packs.values() for code in codes} - {"auto"}):  # auto has no file
        raise ValueError(f"tinyasr: languages {unknown} have no file in packs.h")
    for tag, precision in manifest["precisions"].items():
        want = {f"TinyASR-GGUF/tinyasr-{name}-{tag}.gguf": {"language": codes} if codes else {"pack": name}
                for name, codes in packs.items() if f"TinyASR-GGUF/tinyasr-{name}-{tag}.gguf" not in precision["files"]
                and name not in without.get(tag, ())}
        if precision.get("extra_files") != want:
            raise ValueError(f"tinyasr:{tag}: the catalog's extra_files differ from models/tinyasr/packs.h")


def check_kitten_tags(manifest, root):
    """The page and the CLI name the tags of the catalog, so both runners and the server must know exactly those."""
    listed = sorted(tag[1:-1] for tag in manifest["text_tags"] if tag != "(((word)))")
    native = re.findall(r'U"([a-z]+)"', (root / "models/kitten_tts/kt2n/src/textplan/spans.cc").read_text())
    patch = (root / "models/ggml_tts/sdk-kitten2-expression.patch").read_text()
    gguf = re.findall("[a-z]+", re.search(r'regex tag\(R"\((.*)\)"', patch)[1])
    feelings = re.search(r'kFeelings\[\] = R"\((.*)\)";', (root / "server/src/host.h").read_text(encoding="utf-8"))[1]
    sounds = re.search(r'"\|<(.*)>"', (root / "server/src/host.cc").read_text(encoding="utf-8"))[1]
    server = re.findall("[a-z]+", feelings + sounds)
    if sorted(native) != listed or sorted(gguf) != listed or sorted(server) != listed:
        raise ValueError("kitten-tts-2-gguf: the catalog's text_tags differ from a runner's or the server's")
    # A tag counts for the whole request, so a long text is asked once and not chunk by chunk.
    if ": has_expression(request.text_input->text);" not in patch:
        raise ValueError("kitten-tts-2-gguf: the GGUF runner no longer looks for tags in the whole request")


def check_gpu_packages(manifests, packaging, sources):
    """What the catalog offers on a GPU needs a GPU runner with that plugin in the package, not only the CPU runner."""
    systems = {"linux-x64": "linux-x86_64", "macos-arm64": "darwin-arm64", "windows-x64": "windows"}
    for package, fallback in packaging["cpu_fallbacks"].items():
        system, backend = package.rsplit("-", 1)
        for model, manifest in ((manifest["id"], manifest) for manifest in manifests.values()):
            for tag, precision in manifest["precisions"].items():
                platforms = precision.get("backend_platforms", {}).get(backend)
                if backend not in precision["backends"] or platforms and systems[system] not in platforms:
                    continue
                runner = precision.get("runner", manifest["runner"])
                recipe = packaging["platforms"][package].get(runner)
                if recipe is None:
                    if runner in packaging["platforms"][fallback]:
                        raise ValueError(f"{model}:{tag}: {package} has only the CPU runner {runner!r}")
                    continue  # The CLI refuses a model without any runner.
                config = precision["server_config"]
                patches = config.get("$backend", {})  # "<backend>-<platform>" stands in for the backend's there
                patch = patches.get(f"{backend}-{systems[system]}", patches.get(backend, {}))
                plugin = {**config, **patch}.get("plugin") or config["name"]
                built = next(step.partition("=")[2] for step in recipe["configure"] if step.startswith("-DMM_MODELS="))
                files = [file for name in built.split(";") if name != "stub" for file in (sources / name).rglob("*.cc")]
                if files and not any(f'"{plugin}"' in file.read_text(encoding="utf-8") for file in files):
                    raise ValueError(f"{model}:{tag}: runner {runner!r} of {package} has no plugin {plugin!r}")


def check_cpu_defaults(model, precisions):
    """Each platform with a CPU precision has one CPU default: the general one, or a cpu_default_platforms one."""
    own = {}  # platform -> the precision that names it
    for tag, precision in precisions.items():
        names = precision.get("cpu_default_platforms", [])
        offered = set(precision.get("cpu_platforms") or PLATFORMS) if "cpu" in precision["backends"] else set()
        if not set(names) <= offered & PLATFORMS:
            raise ValueError(f"{model}:{tag}: cpu_default_platforms needs the cpu backend on those platforms")
        for name in names:
            if name in own:
                raise ValueError(f"{model}:{tag}: {name} already has the CPU default {own[name]}")
            own[name] = tag
    for name in PLATFORMS:
        offered = [tag for tag, p in precisions.items()
                   if "cpu" in p["backends"] and name in (p.get("cpu_platforms") or PLATFORMS)]
        general = [tag for tag in offered if "cpu" in precisions[tag]["default_on"]]
        if offered and name not in own and len(general) != 1:
            raise ValueError(f"{model}: {name} needs one CPU default, not {general}; see cpu_default_platforms")


def bits(tag):
    """How wide a precision's weights are, by its name; 0 when the name does not say."""
    if tag == "ternary":
        return 2
    found = re.match(r"(?:int|i?q|nf|nvfp|fp|bf|f)(\d+)", tag)
    return int(found[1]) if found else 0


# An estimate that lists a narrower precision with more memory than a wider one needs a reason here.
MEMORY_ORDER_NOTES = {
    ("chatterbox-turbo", "rocm", "f16", "f32"): "f16 is not measured on an AMD card",
    ("minimax-h3-image", "cuda", "q8_0", "bf16"): "bf16 is kept in 13 bits a value on these cards, q8_0 is not; q8_0 "
                                                  "is not measured, its licence bars the places of our test cards",
    ("qwen-image-2.1-turbo", "cpu", "bf16", "f32"): "most of the resident peak is mapped weights that can be dropped",
    ("wan2.2-ti2v-5b", "metal", "q4_k", "q8_0"): "q4_k has no Metal figure and shows the one for all devices; q8_0 was "
                                                 "measured with a clip of 9 frames",
}


def check_memory_order(manifests):
    """A hint sends people to a precision with less memory, so a guessed figure must not turn the order around."""
    odd = set()
    for manifest in manifests.values():
        rows = {}
        for tag, precision in manifest.get("precisions", {}).items():
            peaks = precision.get("memory_by_backend", {})
            for backend in {*precision.get("backends", []), *peaks}:
                peak = peaks.get(backend, precision)
                if bits(tag) and peak.get("memory_gb"):
                    rows.setdefault(backend, []).append((bits(tag), tag, peak["memory_gb"], peak["memory_gb_source"]))
        for backend, listed in rows.items():
            odd.update((manifest["id"], backend, narrow[1], wide[1]) for narrow in listed for wide in listed
                       if narrow[0] < wide[0] and narrow[2] > wide[2] and "estimate" in (narrow[3], wide[3]))
    for row in sorted(odd - MEMORY_ORDER_NOTES.keys()):
        raise ValueError("{}:{}: on {}, an estimate lists it with more memory than {}: measure both, or add the reason to "
                         "MEMORY_ORDER_NOTES".format(row[0], row[2], row[1], row[3]))
    for row in sorted(MEMORY_ORDER_NOTES.keys() - odd):
        raise ValueError(f"MEMORY_ORDER_NOTES: {row} is in order now; remove its line")


def check_manifests(manifests, checksums, runners_path):
    names = set()
    if runners_path.is_file():
        packaging = read_json(runners_path)
        runners = {name for platform_runners in packaging["platforms"].values() for name in platform_runners}
        # Runners that are built from source (docs/build.md) and not yet in a release package.
        source_builds = packaging.get("source_builds", {})
        for name, recipe in source_builds.items():
            if name in runners or not (runners_path.parents[1] / recipe["docs"].partition("#")[0]).is_file():
                raise ValueError(f"source build {name!r} must be unpackaged and name its build guide")
        runners |= set(source_builds)
        # Linux ARM64 includes Armv8.0 boards (Raspberry Pi 4): Lite must pick its dot-product kernels at run time.
        for recipe in packaging["platforms"].get("linux-arm64-cpu", {}).values():
            for step in recipe.get("sdk", []):
                if "${root}/models/kitten_tts/lite" in step and "-S" in step and "-DENABLE_ARM_ISA_DISPATCH=ON" not in step:
                    raise ValueError("the linux-arm64 Lite build needs -DENABLE_ARM_ISA_DISPATCH=ON to run on Armv8.0")
    else:
        print("Skipping runner-name check until packaging/runners.json is available.")
        runners = None

    for path, manifest in manifests.items():
        model = manifest["id"]
        if "/main/" in manifest.get("license_url", ""):
            raise ValueError(f"{model}: license_url must name a revision, not a branch that can change")
        if path.stem != model or manifest["schema"] != "multimodal.model.v1":
            raise ValueError(f"{path}: expected the canonical model filename and multimodal.model.v1 schema")
        old_names = [name for p in manifest["precisions"].values() for name in p.get("aliases", [])]
        for name in (model, *manifest["aliases"], *old_names):
            if name in names:
                raise ValueError(f"{model}: duplicate catalog ID or alias {name!r}")
            names.add(name)
        for runner in {manifest["runner"], *(p.get("runner", manifest["runner"]) for p in manifest["precisions"].values())}:
            if runners is not None and runner not in runners:
                raise ValueError(f"{model}: runner {runner!r} is missing from {runners_path}")
        check_cpu_defaults(model, manifest["precisions"])
        for name, encoder in manifest.get("text_encoders", {}).items():
            if not re.fullmatch(r"[0-9a-f]{64}", checksums.get(encoder["file"], "")) or not encoder["memory_gb"] > 0:
                raise ValueError(f"{model}: text encoder {name} needs a pinned SHA-256 and its memory_gb")
        owners = [manifest, *manifest["precisions"].values()]
        for file, when in (item for owner in owners for item in owner.get("extra_files", {}).items()):
            if not re.fullmatch(r"[0-9a-f]{64}", checksums.get(file, "")):
                raise ValueError(f"{model}: no valid SHA-256 for the extra file {file} in tools/gguf-release.json")
            if len(when) != 1 or not set(when) <= set(manifest["params"]):
                raise ValueError(f"{model}: extra file {file} needs one of the params and its value")
        defaults = set()  # backends with a general default
        limited = {}  # backend: the platforms that platform-limited defaults serve
        for tag, precision in sorted(manifest["precisions"].items()):  # the order in which the command looks
            source = precision.get("source", manifest.get("source"))
            if (source != "convert" and precision.get("memory_gb", 0) > 0
                    and precision.get("memory_gb_source") not in ("measured", "estimate")):
                raise ValueError(f"{model}:{tag}: positive memory budget needs a source")
            # Voice cloning runs with Metal on the iPhone only: no Mac has run it that way.
            if (model == "chatterbox-turbo-clone" and "metal" in precision["backends"]
                    and precision.get("backend_platforms", {}).get("metal") != ["ios-arm64"]):
                raise ValueError(f"{model}:{tag}: Metal was checked on the iPhone only")
            for backend in precision["default_on"]:
                # One general default per backend. Platform-limited ones replace it where they ship; the first by tag wins,
                # so a later one must ship somewhere that the earlier ones do not.
                platforms = set(precision.get("backend_platforms", {}).get(backend, []))
                taken = platforms <= limited.get(backend, set()) if platforms else backend in defaults
                if taken or backend not in precision["backends"]:
                    raise ValueError(f"{model}:{tag}: invalid or duplicate default for {backend}")
                if platforms:
                    limited.setdefault(backend, set()).update(platforms)
                else:
                    defaults.add(backend)
            for backend, platforms in precision.get("backend_platforms", {}).items():
                if (backend == "cpu" or backend not in precision["backends"] or not platforms
                        or not set(platforms) <= PLATFORMS):
                    raise ValueError(f"{model}:{tag}: invalid backend_platforms entry for {backend}")
            # Kokoro's other precisions run with Metal on the iPhone only: no Mac has run them that way.
            if (model == "kokoro" and tag != "f32" and "metal" in precision["backends"]
                    and precision.get("backend_platforms", {}).get("metal") != ["ios-arm64"]):
                raise ValueError(f"{model}:{tag}: Metal was checked on the iPhone only")
            floors = precision.get("cuda_min_compute_capability_by_platform")
            if floors is not None:
                cuda_platforms = precision.get("backend_platforms", {}).get("cuda", [])
                if (not isinstance(floors, dict) or not floors or set(floors) != set(cuda_platforms)
                        or len(floors) != len(cuda_platforms) or "cuda" not in precision["backends"]
                        or any(not isinstance(floor, list) or len(floor) != 2
                               or any(type(value) is not int for value in floor)
                               or floor[0] < 1 or floor[1] < 0 for floor in floors.values())):
                    raise ValueError(f"{model}:{tag}: invalid platform-specific CUDA floors")
            newest = precision.get("cuda_default_max_compute_capability_by_platform", {})
            if newest and (not set(newest) <= set(precision.get("backend_platforms", {}).get("cuda", []))
                           or any(floor > ceiling for platform, ceiling in newest.items()
                                  for floor in [(floors or {}).get(platform,
                                                precision.get("cuda_min_compute_capability", [0, 0]))])):
                raise ValueError(f"{model}:{tag}: invalid default CUDA ceiling")
            cpu_platforms = precision.get("cpu_platforms")
            if cpu_platforms is not None and ("cpu" not in precision["backends"] or not cpu_platforms
                                              or not set(cpu_platforms) <= PLATFORMS):
                raise ValueError(f"{model}:{tag}: invalid cpu_platforms")
            # ZONOS3 drops passages of a long text that it is given whole, so the server gives it the text in parts.
            if model == "zonos3-mini" and precision.get("server_config", {}).get("max_chunk_chars") != 300:
                raise ValueError(f"{model}:{tag}: long texts need max_chunk_chars 300")
            # More CPU seats hold more requests in memory, so every CPU that offers them needs a measured figure.
            if "cpu_max_inflight" in precision.get("server_config", {}) and not (
                    cpu_platforms and all(precision.get("cpu_memory_by_platform", {}).get(platform, {}).get(
                        "memory_gb_source") == "measured" for platform in cpu_platforms)):
                raise ValueError(f"{model}:{tag}: cpu_max_inflight needs latency and memory measured on every "
                                 "CPU platform it lists, in cpu_memory_by_platform")
            for backend, peak in precision.get("memory_by_backend", {}).items():
                if backend.removesuffix("-windows") not in precision["backends"]:
                    raise ValueError(f"{model}:{tag}: memory peak for unavailable backend {backend}")
                check_memory_peak(model, tag, backend, peak)
            cuda_platforms = set(precision.get("backend_platforms", {}).get("cuda") or PLATFORMS)
            if "cuda" not in precision["backends"]:
                cuda_platforms = set()
            for cuda_platform, peak in precision.get("cuda_memory_by_platform", {}).items():
                if cuda_platform not in cuda_platforms:
                    raise ValueError(f"{model}:{tag}: CUDA memory peak for unavailable platform")
                check_memory_peak(model, tag, cuda_platform, peak)
            short = set(precision.get("cpu_if_gpu_memory_short", []))
            if short and not (short <= cuda_platforms and "cpu" in precision["backends"]):
                raise ValueError(f"{model}:{tag}: cpu_if_gpu_memory_short needs CUDA and the CPU on those platforms")
            cpu_peaks = precision.get("cpu_memory_by_platform", {})
            if (not isinstance(cpu_peaks, dict) or cpu_peaks and (
                    "cpu" not in precision["backends"] or not set(cpu_peaks) <= set(cpu_platforms or PLATFORMS))):
                raise ValueError(f"{model}:{tag}: CPU memory peak for unavailable platform")
            for cpu_platform, peak in cpu_peaks.items():
                check_memory_peak(model, tag, cpu_platform, peak)
            for file in precision["files"]:
                if not re.fullmatch(r"[0-9a-f]{64}", checksums.get(file, "")):
                    raise ValueError(f"{model}:{tag}: no valid SHA-256 for {file} in tools/gguf-release.json")
            for voice, pack in precision.get("voice_packs", {}).items():
                files = pack["files"]
                if not files or not all(re.fullmatch(r"[0-9a-f]{64}", checksums.get(file, "")) for file in files):
                    raise ValueError(f"{model}:{tag}: voice {voice} needs pinned files in tools/gguf-release.json")
            for file in precision.get("sha256_sidecars", []):
                if file not in precision["files"]:
                    raise ValueError(f"{model}:{tag}: checksum sidecar refers to an unlisted file {file}")

    if runners is not None:
        check_gpu_packages(manifests, packaging, runners_path.parents[1] / "models")

    print(f"Checked {len(manifests)} manifests for unique model IDs and aliases and pinned SHA-256 entries.")
    if runners is not None:
        print(f"Checked runner names against {runners_path.name}.")


def cpu_limited():
    """Whether a CPU set or a quota leaves this process fewer CPUs than the computer has (Linux)."""
    if not hasattr(os, "sched_getaffinity"):
        return False
    quota, quota_v1 = Path("/sys/fs/cgroup/cpu.max"), Path("/sys/fs/cgroup/cpu/cpu.cfs_quota_us")
    return (len(os.sched_getaffinity(0)) < os.sysconf("SC_NPROCESSORS_ONLN")
            or quota.is_file() and not quota.read_text().startswith("max")
            or quota_v1.is_file() and int(quota_v1.read_text()) > 0)  # cgroup v1; -1 means no limit


def legacy_config(get_model, model, tag, backend, destination, release_root, checksums):
    cache_paths = {}
    config_name = "server.json"

    from ready_gguf import release_source

    def fetch_ready(files):
        for remote, local in files.items():
            # The writers may name files of the previous weights layout; they resolve through the layout map.
            source = release_source(remote)
            if source is None or source[0] == "member" or source[1] not in checksums:
                raise ValueError(f"legacy pack requested unpinned file {remote}")
            # The writers download to a temporary directory, then rename its pack into place.
            pack_path = local.relative_to(destination.parent).parts[2:]
            if source[0] == "file":
                cache_paths[str(destination.joinpath(*pack_path))] = str(release_root / source[1])
            local.parent.mkdir(parents=True, exist_ok=True)
            local.touch()
        return True

    def fetch_external(_repository, _revision, _remote, local, checksum):
        names = [name for name, digest in checksums.items() if digest == checksum]
        if len(names) != 1:
            raise ValueError(f"{local.name}: legacy asset checksum does not identify a unique pinned file")
        fetch_ready({names[0]: local})

    def no_conversion(*_args, **_kwargs):
        raise ValueError(f"{model}:{tag} on {backend}: legacy writer attempted conversion in an offline config test")

    with patch.object(get_model, "fetch_ready_pack", fetch_ready), \
            patch.object(get_model, "fetch_gguf", fetch_external), \
            patch.object(get_model, "fetch_snapshot", no_conversion), \
            patch.object(get_model, "env_python", no_conversion), \
            patch.object(get_model, "run", no_conversion):
        if model == "kokoro":
            get_model.download_kokoro(backend, destination, "f32" if tag == "f32-multilingual" else tag,
                                     multilingual=tag == "f32-multilingual")
        elif model == "whisper-turbo":
            get_model.download_whisper(backend, destination, tag)
        elif model == "qwen3-tts-custom":
            native_cpu = backend == "cpu"
            linux_x86 = sys.platform == "linux" and platform.machine() == "x86_64"
            apple_arm = sys.platform == "darwin" and platform.machine() == "arm64"
            implicit = "bf16" if not native_cpu or linux_x86 else "q8_0" if apple_arm else "f32"
            get_model.qwen_tts_native("qwen3-tts-custom-native", backend, destination,
                                      precision_flag=None if tag == implicit else tag)
        elif model == "ltx-2.5-dev":
            get_model.ltx(backend, destination, None if tag == "q8_0" else tag)
        elif model == "flux-3-image-klein":
            get_model.flux(backend, destination, None if tag == "q8_0" else tag)
            config_name = "server-packed.json"

    def translate_paths(value):
        if isinstance(value, dict):
            return {key: translate_paths(item) for key, item in value.items()}
        if isinstance(value, list):
            return [translate_paths(item) for item in value]
        return cache_paths.get(value, value) if isinstance(value, str) else value

    return translate_paths(read_json(destination / config_name))


def check_runner_configs(root, binary, manifests, checksums):
    sys.path.insert(0, str(root / "tools"))
    import get_model

    model_ids = ("kokoro", "whisper-turbo", "qwen3-tts-custom", "ltx-2.5-dev")
    recipe_ids = {"kokoro": "kokoro", "whisper-turbo": "whisper", "ltx-2.5-dev": "ltx"}
    by_id = {manifest["id"]: manifest for manifest in manifests.values()}
    total = 0
    with TemporaryDirectory() as folder:
        scratch = Path(folder).resolve()
        release_root = scratch / "release with spaces"

        def compare_config(model_id, tag, backend):
            destination = scratch / f"{model_id}-{tag}-{backend}"
            expected = legacy_config(get_model, model_id, tag, backend, destination, release_root, checksums)
            result = subprocess.run(
                [str(binary), str(root / "models/catalog"), model_id, tag, backend, str(release_root)],
                check=True, stdout=subprocess.PIPE, text=True,
            )
            actual = json.loads(result.stdout)
            actual["models"][0].pop("live_max_inflight", None)  # for `serve`; it is no setting of the runner
            if model_id == "kokoro":  # only `run` and `serve` know that the files are checked
                entry = actual["models"][0]
                del entry["options"]["verify_sha256"]
                if not entry["options"]:
                    del entry["options"]
            # "$cpu_limit:within:N" gives fewer than N under a CPU set or quota; the legacy writers know no limit.
            if model_id == "ltx-2.5-dev" and cpu_limited():
                for ours, theirs in zip(actual["models"], expected["models"]):
                    options, legacy = ours.get("options", {}), theirs.get("options", {})
                    if 0 < options.get("threads", 0) < legacy.get("threads", 0):
                        legacy["threads"] = options["threads"]
            if actual != expected:
                raise ValueError(f"{model_id}:{tag} on {backend}: generated server.json differs\n"
                                 f"legacy: {json.dumps(expected, sort_keys=True)}\n"
                                 f"catalog: {json.dumps(actual, sort_keys=True)}")

        for model_id in model_ids:
            model = by_id[model_id]
            tested = 0
            recipe = recipe_ids.get(model_id)
            legacy_backends = get_model.CONVERTERS[recipe][1] if recipe else get_model.DEVICE_KIND
            for tag, precision in model["precisions"].items():
                if precision.get("source", model.get("source")) == "convert":
                    continue
                for backend in precision["backends"]:
                    if backend not in legacy_backends or backend == "android":
                        continue  # These routes have no legacy server.json to compare.
                    compare_config(model_id, tag, backend)
                    tested += 1
            if not tested:
                raise ValueError(f"{model_id}: no desktop runner configs were checked")
            total += tested
            print(f"{model_id:<21} {tested:>2} config variants matched")
        if sys.platform == "linux":
            for tag in ("q8_0", "q4_k"):
                compare_config("flux-3-image-klein", tag, "cuda")
                total += 1
            print("flux-3-image-klein     2 packed CUDA config variants matched")
    print(f"Matched {total} runner configs with the existing pack writers.")


def check_upscale_seats(manifests):
    """On a card the server upscales the next picture while it encodes the one before, which takes a second seat."""
    for manifest in manifests.values():
        if manifest["kind"] != "upscale":
            continue
        for tag, precision in manifest["precisions"].items():
            seats = precision["server_config"]["$backend"].get("cuda", {}).get("max_inflight")
            if "cuda" in precision["backends"] and seats != 2:
                raise ValueError(f"{manifest['id']}:{tag}: CUDA needs max_inflight 2, not {seats}")


def check_reference_words(manifests):
    # `--voice NAME` and the page send a saved voice's words through this parameter; with the input alone they are lost.
    for path, manifest in manifests.items():
        takes = any(entry.get("server") == "reference_text" for entry in manifest.get("inputs", {}).values())
        sends = any(entry.get("server") == "reference_text" for entry in manifest.get("params", {}).values())
        if manifest.get("kind") == "speech" and takes and not sends:
            raise ValueError(f"{path.name}: the reference_text input needs a reference_text parameter for saved voices")


def check_iphone_bf16(manifests):
    """BF16 Parakeet (v3 and Ultra) and Qwen3-ASR use Metal on the iPhone only; every other platform keeps them on the CPU."""
    for model in ("parakeet", "parakeet-ultra", "qwen3-asr"):
        bf16 = manifests[model]["precisions"]["bf16"]
        for platform in sorted(PLATFORMS):
            offered = {backend for backend in bf16["backends"]
                       if platform in bf16.get("backend_platforms", {}).get(backend, [platform])}
            expected = {"cpu", "metal"} if platform == "ios-arm64" else {"cpu"}
            if offered != expected or bf16["default_on"]:
                raise ValueError(f"{model}:bf16: {platform} offers {sorted(offered)}, expected {sorted(expected)} "
                                 "and no default")


def check_mac_defaults(manifests):
    """What a 16 GB Mac takes by itself must fit there, or it warns about a model that runs. A model that reads weights
    from the file when memory is short says in minimum_gb how little it needs."""
    for model, manifest in manifests.items():
        for tag, precision in manifest["precisions"].items():
            memory = precision.get("memory_by_backend", {}).get("metal", precision)
            needs = memory.get("minimum_gb", memory.get("memory_gb", 0))
            # Ideogram's default text encoder is too large: docs/models/ideogram.md names a smaller one for such a Mac.
            if "metal" in precision["default_on"] and needs > 16 * 2 / 3 and model != "ideogram-4.6-dev":
                raise ValueError(f"{model}:{tag}: needs {needs} GiB, too much for the GPU of a 16 GB Mac")


def check_mac_memory(manifests, sizes):
    """No memory figure of a Mac may be smaller than the files that stay in its memory: a process footprint leaves out the
    weights that Metal reads from the mapped file. minimum_gb is the one place that says how little a model needs which
    reads weights from the file when memory is short."""
    for model, manifest in manifests.items():
        for tag, precision in manifest["precisions"].items():
            memory = precision.get("memory_by_backend", {}).get("metal", precision).get("memory_gb", 0)
            if "metal" not in precision["backends"] or memory <= 0:  # without a figure, the size of the files counts
                continue
            config = precision["server_config"]
            metal = config.get("$backend", {}).get("metal", {})
            options = {**config.get("options", {}), **metal.get("options", {})}
            assets = {**config.get("assets", {}), **metal.get("assets", {})}
            loaded = {value.removeprefix("$file:"): part for part, value in reversed(assets.items()) if isinstance(value, str)}
            loaded = {file: part for file, part in loaded.items() if file in sizes} or dict.fromkeys(precision["files"], "")
            # Packs of several files name a folder: there the file says what it is.
            loaded = {file: "text" if part.startswith("text") or "text_encoder" in file else part for file, part in loaded.items()}
            # Options that never load a part whole. A text encoder's word table, up to a tenth, always stays in the file.
            text = 0 if any(options.get(name) for name in ("stream_text", "stream_text_weights", "text_encoder_offload")) else .9
            share = {"text": text, "diffusion": 0 if options.get("dit_offload") else 1, "vae": 0 if options.get("vae_offload") else 1}
            parts = [sizes[file] * share.get(part, 1) / 2**30 for file, part in loaded.items()]
            held = max(parts) if options.get("stage_weights") else sum(parts)  # stage_weights: one part at a time
            if memory < held * .99:
                raise ValueError(f"{model}:{tag}: a Mac holds {held:.1f} GiB of files, more than its memory_gb {memory}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--runners", type=Path, help="runner manifest path, defaults to packaging/runners.json")
    parser.add_argument("--config", type=Path, help="compare configs using the mm_catalog_test binary")
    args = parser.parse_args()
    root = args.root.resolve()
    try:
        manifests = {path: read_json(path) for path in sorted((root / "models/catalog").glob("*.json"))}
        if not manifests:
            raise ValueError("models/catalog contains no manifests")
        release = read_json(root / "tools/gguf-release.json")
        checksums = release["sha256"]
        for file, revision in release.get("file_revisions", {}).items():
            if file not in checksums or not re.fullmatch(r"[0-9a-f]{40}", revision):
                raise ValueError(f"tools/gguf-release.json: file revision for {file} needs a pinned SHA-256 and a commit")
        for file, source in release.get("file_sources", {}).items():
            repository, revision, path = (source[name] for name in ("repository", "revision", "path"))
            if (not re.fullmatch(r"[0-9a-f]{64}", checksums.get(file, ""))
                    or not re.fullmatch(r"[A-Za-z0-9._-]+/[A-Za-z0-9._-]+", repository)
                    or {".", ".."}.intersection(repository.split("/"))
                    or not re.fullmatch(r"[0-9a-f]{40}", revision)
                    or {"", ".", ".."}.intersection(path.split("/"))
                    or re.search(r"[\\:\x00-\x1f\x7f]", path)):
                raise ValueError(f"tools/gguf-release.json: invalid pinned publisher source for {file}")
        sizes = release["sizes"]
        for file in checksums.keys() ^ sizes.keys():
            raise ValueError(f"tools/gguf-release.json: {file} needs both a SHA-256 and a size in bytes")
        if not all(type(size) is int and size > 0 for size in sizes.values()):
            raise ValueError("tools/gguf-release.json: sizes must be positive integers")
        if args.config is None:
            check_manifests(manifests, checksums, args.runners or root / "packaging/runners.json")
            check_iphone_bf16({manifest["id"]: manifest for manifest in manifests.values()})
            check_upscale_seats(manifests)
            check_memory_order(manifests)
            check_reference_words(manifests)
            check_mac_defaults({manifest["id"]: manifest for manifest in manifests.values()})
            check_mac_memory({manifest["id"]: manifest for manifest in manifests.values()}, sizes)
            check_kitten_voices({manifest["id"]: manifest for manifest in manifests.values()}, root)
            check_tinyasr_packs(next(manifest for manifest in manifests.values() if manifest["id"] == "tinyasr"), root)
            check_kitten_tags(next(manifest for manifest in manifests.values() if manifest["id"] == "kitten-tts-2-gguf"), root)
        else:
            check_runner_configs(root, args.config.resolve(), manifests, checksums)
    except (OSError, ValueError, KeyError, subprocess.CalledProcessError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
