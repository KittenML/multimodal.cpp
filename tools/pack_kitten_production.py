#!/usr/bin/env python3
"""Prepare local, language-specific Kitten TTS 2 ONNX packs from pinned snapshots.

The existing kitten plugin accepts one language per model instance. Each generated
server descriptor names the original, unchanged ONNX graph and a small pack
of vocabulary and voices. Public model/voice dispatch remains with the gateway.
Run where the pinned Hugging Face snapshots and frontend assets are available.
"""
import argparse
import ast
import hashlib
import json
import re
import shutil
import tempfile
import zipfile
from pathlib import Path

PRODUCTION_REVISIONS = {
    "kitten-tts-2-mini": "c01797caec3967b400da457656e011eb81f530a4",
    "kitten-tts-2-nano": "54526b8d8e45333cd720d3a082c106aacf416064",
    "kitten-tts-2-pico": "da8c9d029e16d9302f1827adb303d92316e25f73",
}
MIN_AUDIO_SECONDS = 250
MAX_AUDIO_SECONDS = (2**31 - 1) // 24000
EXPECTED_COUNTS = {
    "kitten-tts-2-mini": (16, 118),
    "kitten-tts-2-nano": (8, 37),
    "kitten-tts-2-pico": (8, 30),
}


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def source_file(root, name):
    relative = Path(name)
    if relative.is_absolute() or ".." in relative.parts:
        raise ValueError(f"invalid snapshot path: {name}")
    path = root / relative
    if not path.is_file():
        raise ValueError(f"missing snapshot file: {path}")
    return path


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def voice_data(archive, key):
    """Read the float32 [length, 256] NPY array without changing bytes."""
    with archive.open(key + ".npy") as stream:
        magic = stream.read(8)
        if magic[:6] != b"\x93NUMPY" or len(magic) != 8 or magic[6] not in (1, 2, 3):
            raise ValueError(f"{key}: invalid NPY header")
        length_bytes = 2 if magic[6] == 1 else 4
        header_size = int.from_bytes(stream.read(length_bytes), "little")
        if not 0 < header_size <= 65536:
            raise ValueError(f"{key}: invalid NPY header length")
        header = ast.literal_eval(stream.read(header_size).decode("utf-8" if magic[6] == 3 else "latin1"))
        shape = header["shape"]
        if (
            header["descr"] != "<f4"
            or header["fortran_order"] is not False
            or not isinstance(shape, tuple)
            or len(shape) != 2
            or not isinstance(shape[0], int)
            or not 1 <= shape[0] <= 512
            or shape[1] != 256
        ):
            raise ValueError(f"{key}: expected little-endian row-major float32 [1..512,256], got {header}")
        size = shape[0] * 256 * 4
        data = stream.read(size + 1)
        if len(data) != size:
            raise ValueError(f"{key}: incorrect voice array size")
        return data


def asset_manifest(path):
    if path.is_file():
        return {"path": str(path), "files": {path.name: sha256(path)}}
    if not path.is_dir():
        raise ValueError(f"missing frontend assets: {path}")
    files = {str(file.relative_to(path)): sha256(file) for file in sorted(path.rglob("*")) if file.is_file()}
    if not files:
        raise ValueError(f"empty frontend assets: {path}")
    return {"path": str(path), "files": files}


def prepare(model, snapshot, output, g2p, phonemizer_data, threads, workers, languages=None,
            max_audio_seconds=None):
    revision = PRODUCTION_REVISIONS[model]
    snapshot = snapshot.absolute()
    expected_repo = "models--KittenML--" + model
    if snapshot.name != revision or snapshot.parent.name != "snapshots" or snapshot.parent.parent.name != expected_repo:
        raise ValueError(f"expected {expected_repo}/snapshots/{revision}; received {snapshot}")
    output = output.absolute()
    if output.exists():
        raise ValueError(f"output already exists: {output}")
    if not 1 <= threads <= 128 or not 1 <= workers <= 4:
        raise ValueError("threads must be 1..128 and workers 1..4")
    if max_audio_seconds is not None and (not isinstance(max_audio_seconds, int) or
                                          not MIN_AUDIO_SECONDS <= max_audio_seconds <= MAX_AUDIO_SECONDS):
        raise ValueError(f"max_audio_seconds must be {MIN_AUDIO_SECONDS}..{MAX_AUDIO_SECONDS}")
    config_path = source_file(snapshot, "config.json")
    config = json.loads(config_path.read_text(encoding="utf-8"))
    if config["type"] != "KITTEN2_TINY" or config.get("sample_rate", 24000) != 24000:
        raise ValueError("expected the pinned 24 kHz Kitten TTS 2 compact graph")
    vocab = source_file(snapshot, config.get("vocab", "vocab.json"))
    language_map = config["languages"]
    voice_map = config["voices"]
    if set(language_map) != set(voice_map) or (len(language_map), sum(map(len, voice_map.values()))) != EXPECTED_COUNTS[model]:
        raise ValueError("snapshot language/voice coverage differs from the pinned catalog")
    selected = list(language_map) if languages is None else list(dict.fromkeys(languages))
    if not selected or any(language not in language_map for language in selected):
        raise ValueError("requested language missing from snapshot")
    required_assets = {}
    if "en" in selected:
        required_assets["g2p"] = asset_manifest(g2p.absolute())
    if any(language != "en" for language in selected):
        required_assets["phonemizer_data"] = asset_manifest(phonemizer_data.absolute())
    checksums = {
        str(config_path.relative_to(snapshot)): sha256(config_path),
        str(vocab.relative_to(snapshot)): sha256(vocab),
    }
    if "en" in selected:
        baseline_g2p = Path(config.get("g2p_dir", "g2p"))
        if baseline_g2p.is_absolute() or ".." in baseline_g2p.parts:
            raise ValueError(f"invalid baseline frontend path: {baseline_g2p}")
        original = asset_manifest(snapshot / baseline_g2p)
        for name, digest in original["files"].items():
            checksums[str(baseline_g2p / name)] = digest
    manifest = {
        "public_model": model,
        "revision": revision,
        "snapshot": str(snapshot),
        "source_sha256": checksums,
        "frontend_assets": required_assets,
        "languages": {},
    }
    descriptors = []
    engines = {}
    # Only small pack artifacts are written. The original graph (including any external
    # data files beside it) is read directly from the pinned baseline snapshot.
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=output.name + ".", dir=output.parent) as temporary:
        root = Path(temporary) / "packs"
        root.mkdir()
        for language in selected:
            if not re.fullmatch("[a-z]{2}", language):
                raise ValueError(f"unexpected language code: {language}")
            spec = language_map[language]
            graph = source_file(snapshot, spec["model_file"])
            voices = source_file(snapshot, spec["voices"])
            for path in (graph, voices):
                key = str(path.relative_to(snapshot))
                if key not in checksums:
                    checksums[key] = sha256(path)
            pack = root / language
            (pack / "voices").mkdir(parents=True)
            shutil.copyfile(vocab, pack / "vocab.json")
            entries = []
            style_sha256 = {}
            with zipfile.ZipFile(voices) as archive:
                for voice in voice_map[language]:
                    key = voice["key"]
                    if not re.fullmatch("[a-z]+", key):
                        raise ValueError(f"unexpected voice key: {key}")
                    canonical = f"{key}_{language}"
                    if canonical in style_sha256:
                        raise ValueError(f"duplicate voice: {canonical}")
                    aliases = list(dict.fromkeys([key, voice["name"]]))
                    data = voice_data(archive, key)
                    (pack / "voices" / f"{len(entries)}.f32").write_bytes(data)
                    style_sha256[canonical] = hashlib.sha256(data).hexdigest()
                    entries.append({"name": canonical, "aliases": aliases, "speed": 1.0})
            write_json(pack / "kitten.json", {
                "version": 1,
                "model": model,
                "tiny": True,
                "language": language,
                "phonemizer": config.get("phonemizer", "v1"),
                "voices": entries,
            })
            private_name = f"{model}--{language}"
            frontend_option = "g2p" if language == "en" else "phonemizer_data"
            # The core ABI supports one plugin instance per engine.
            engine_name = f"compact-cpu--{private_name}"
            engines[engine_name] = {"device_kind": "cpu", "device": 0}
            descriptor = {
                "name": private_name,
                "backend": "multimodal",
                "engine": engine_name,
                "plugin": "kitten",
                "pack": str(output / language),
                "revision": revision,
                "dtype": "fp32",
                "quant": "int8",
                "default_voice": entries[0]["name"],
                "options": {
                    "input": "text",
                    "model": str(graph),
                    frontend_option: required_assets[frontend_option]["path"],
                    "threads": threads,
                    "workers": workers,
                },
            }
            if max_audio_seconds is not None:
                descriptor["options"]["max_audio_seconds"] = max_audio_seconds
            descriptors.append(descriptor)
            manifest["languages"][language] = {
                "private_model": private_name,
                "graph": spec["model_file"],
                "voice_pack": spec["voices"],
                "voice_sha256": style_sha256,
                "default_voice": entries[0]["name"],
            }
        write_json(root / "manifest.json", manifest)
        write_json(root / "models.json", {
            "engines": engines,
            "models": descriptors,
        })
        root.rename(output)
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", choices=PRODUCTION_REVISIONS)
    parser.add_argument("snapshot", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--g2p", type=Path, required=True, help="candidate English frontend assets")
    parser.add_argument("--phonemizer-data", type=Path, required=True, help="candidate multilingual frontend assets")
    parser.add_argument("--threads", type=int, required=True, help="match the baseline's resolved ORT intra-op threads")
    parser.add_argument("--workers", type=int, required=True, help="candidate worker count for the current comparison")
    parser.add_argument("--language", action="append", help="select one or more locales for a test; default all")
    parser.add_argument("--max-audio-seconds", type=int,
                        help="explicit total per-request audio limit in seconds; otherwise use the runtime default")
    args = parser.parse_args()
    prepare(args.model, args.snapshot, args.output, args.g2p, args.phonemizer_data,
            args.threads, args.workers, args.language, args.max_audio_seconds)


if __name__ == "__main__":
    main()
