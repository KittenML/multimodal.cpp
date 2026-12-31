#!/usr/bin/env python3
"""Pack the pinned Pokka Mini 1.1 checkpoint for English preset synthesis.

Without arguments it downloads the pinned files from bgub/pokka and writes pokka-mini-<precision>.gguf into
build/pokka-mini/<precision>/. A local snapshot with the original repository layout can be given instead.
F32 keeps the parameter bytes in their source precision and layout; F16 and Q8_0 change matrix storage.
"""

import argparse
import gzip
import hashlib
import json
from pathlib import Path
import struct
import tempfile

from safetensors_to_gguf import ALIGN, TYPES, string, tensors, write_gguf


MODEL_REVISION = "1d01f1defb43f71f35869675f0dd00be3a366ed1"
SOURCE_REVISION = "2a3e42b859165804536a8299b20c634f89fbf79a"
MODEL_FILE = "pokka-mini-pytorch/model.safetensors"
VOCOS_FILE = "pokka-vocos/pokka-vocos.safetensors"
MODEL_SHA256 = "7ed3b89841d080bc12fe9cdf1b2c2b47812770260621230a49b4df662ae39d8d"
VOCOS_SHA256 = "a9763eb8bdb44ec7db29d720e96906fc105bb5517e1f85347e246bb5b812f3ef"
VOICES_DIR = "pokka-mini-q8/voices"
LATENT_WIDTH = 32
STORAGE_TYPES = {"f32": 0, "f16": 1, "q8_0": 7}
F32_PROJECTIONS = {"lm.speaker_proj_weight", "lm.input_linear.weight", "lm.out_eos.weight"}

VOICE_SHA256 = {
    "en-au-m": "55945123010e36f855275dfdda94ac04ca15f609497daad2ef555a25b3fef396",
    "en-gb-f": "a751f195ef83bce4785d766a00def0a60134a8dc4699115de21ad01098ae3497",
    "en-gb-m": "4c4d727291d330dc415f79d0b247a0d00ca6677477eb75eb9fc30677f5159f1f",
    "en-gb-m2": "151a3a720d9350896836b28ef1ecafd3e61956b8bc072d43d31fbe1b6c9925b1",
    "en-gb-m3": "bf5104d9a2a7984f06797330b73848f049da648324b34b21afc5704e338b7d2c",
    "en-intl-f": "46e70765937a0d45d8a5e59133f45fec5f53676e48c603828c97f83a7b5c13b8",
    "en-intl-m": "2882f57827e82754390c290779cac03889acde3407a97132f44e582796eab0b5",
    "en-us-f": "be449ded6dae9556589dde9accdc56328596982e68df619246ee73a526fd2989",
    "en-us-f2": "b47676c4fb205cb32ae8b869f8787d30d54c2ded50cd62e2a0730eb6b257ab5a",
    "en-us-m": "c6087d75fbc9541d9a7697be533c83bc1f32cb2960104d879ecab9a6cdc207f5",
    "en-us-m2": "602350dde103ab48ba053445220bbbf92c23f1a3854cf4f312ee56c93b738247",
}

ASSET_SHA256 = {
    "en_us.json.gz": "321b89f9cb51f374bee52c06d29a12af8bace6319266568d37c61185163f99b0",
    "en_gb.json.gz": "d428710d59953a0025471750112ba8c60f2e9c355d6127cc3341d49097242a55",
    "en_pos.bin.gz": "bc01b62dbef62ebc5620f0b43671598dd4b2543bba663fc7e4ff4c46a21f5327",
}


def read_blob(path, blob_id):
    data = path.read_bytes()
    actual = hashlib.sha1(f"blob {len(data)}\0".encode() + data).hexdigest()
    if actual != blob_id:
        raise ValueError(f"{path}: expected Git blob {blob_id}, got {actual}")
    return data


def verify_file(path, expected_sha256):
    with path.open("rb") as f:
        digest = hashlib.sha256()
        for block in iter(lambda: f.read(1 << 20), b""):
            digest.update(block)
    actual = digest.hexdigest()
    if actual != expected_sha256:
        raise ValueError(f"{path}: expected SHA-256 {expected_sha256}, got {actual}")


def pack_model(snapshot):
    lm = snapshot / MODEL_FILE
    vocos = snapshot / VOCOS_FILE
    verify_file(lm, MODEL_SHA256)
    verify_file(vocos, VOCOS_SHA256)

    selected = []
    prefixes = {
        "flow_lm.transformer.layers.": "lm.block.",
        "flow_lm.flow_net.": "flow.",
        "flow_lm.": "lm.",
    }
    for name, *record in tensors(lm):
        if name.startswith("mimi."):
            continue
        for source, target in prefixes.items():
            if name.startswith(source):
                selected.append((target + name[len(source):], *record))
                break
        else:
            raise ValueError(f"unexpected checkpoint tensor {name}")

    for name, *record in tensors(vocos):
        if not name.startswith("vocos."):
            raise ValueError(f"unexpected Vocos tensor {name}")
        selected.append((name, *record))
    return selected


def pack_voices(snapshot):
    voices_dir = snapshot / VOICES_DIR
    registry = json.loads(read_blob(voices_dir / "voices.json", "0c409c953d13a9418908abde617c454cc34e57d8"))
    english = [voice for voice in registry["voices"] if voice["lang"] == "en"]
    if sorted(voice["id"] for voice in english) != sorted(VOICE_SHA256):
        raise ValueError("English voice registry differs from the pinned preset list")
    presets = []
    for voice in english:
        voice_id = voice["id"]
        path = voices_dir / "presets" / f"{voice_id}.safetensors"
        verify_file(path, VOICE_SHA256[voice_id])
        name, spec, source, base = next(record for record in tensors(path) if record[0] == "voice_latents")
        expected_shape = [voice["voice_frames"], LATENT_WIDTH]
        if spec["shape"] != expected_shape:
            raise ValueError(f"{path}: {name} has shape {spec['shape']}, expected {expected_shape}")
        presets.append((f"voice.{voice_id}", spec, source, base))
    return presets, {
        "voices": english,
        "default_by_lang": {"en": registry["default_by_lang"]["en"]},
        "default_by_variety": {
            variety: voice_id for variety, voice_id in registry["default_by_variety"].items()
            if voice_id in VOICE_SHA256
        },
    }


def pack_metadata(snapshot, registry, precision):
    frontend = snapshot / "frontend"
    pin_json = read_blob(frontend / "frontend-pin.json", "3f8ebb3e40feb55cc3bc48feadc7e10d109447b3").decode("utf-8")
    pin = json.loads(pin_json)
    tokenizer = frontend / "tokenizer-v5.json"
    verify_file(tokenizer, pin["tokenizer_sha256"])

    template = snapshot / "pokka-mini-q8/config.json"
    mini = json.loads(read_blob(template, "da54518a06b54d43b529b4eaa4377dcebc16723f"))
    vocos = json.loads(read_blob(snapshot / "pokka-vocos/config.json", "68cf596427a73bf8c26560057f377a63d6048334"))
    strings = {
        "general.architecture": "pokka_mini",
        "general.name": "Pokka Mini 1.1",
        "pokka_mini.source.model_revision": MODEL_REVISION,
        "pokka_mini.source.code_revision": SOURCE_REVISION,
        "pokka_mini.source.model_sha256": MODEL_SHA256,
        "pokka_mini.source.vocos_sha256": VOCOS_SHA256,
        "pokka_mini.model.config_json": json.dumps(mini["arch"]),
        "pokka_mini.synthesis.defaults_json": json.dumps(mini["defaults"]),
        "pokka_mini.vocos.config_json": json.dumps(vocos["config"]),
        "pokka_mini.frontend.pin_json": pin_json,
        "pokka_mini.voices.registry_json": json.dumps(registry, ensure_ascii=False),
        "tokenizer.huggingface.json": tokenizer.read_text(encoding="utf-8"),
    }
    kv = [
        ("general.alignment", 4, struct.pack("<I", ALIGN)),
        ("general.file_type", 4, struct.pack("<I", STORAGE_TYPES[precision])),
        ("pokka_mini.layout_version", 4, struct.pack("<I", 1)),
    ]
    kv.extend((key, 8, string(value)) for key, value in strings.items())
    kv.extend(pack_sidecars(snapshot))
    return kv, mini["arch"], vocos["config"]


def pack_sidecars(snapshot):
    # Embedded-file format read by vc::extract_gguf_file.
    notices = {
        "LICENSE": "ccf03a71157f170d0e7cf89e76e63f3442beb641",
        f"{VOICES_DIR}/ATTRIBUTION.md": "4d3df69552c5239cdd0828342788a65ac7b53ca3",
        "frontend/assets/LICENSES.md": "87f57aee9ff8144c9ca38a629ac4fc1ac8d604c2",
        "frontend/assets/READINGS-LICENSES.txt": "a8f2864e8c7b3e4b9e777e0742a994539fe3f4ee",
    }
    files = {name: read_blob(snapshot / name, blob) for name, blob in notices.items()}
    for name, expected in ASSET_SHA256.items():
        relative = f"frontend/assets/{name}"
        path = snapshot / relative
        verify_file(path, expected)
        files[relative.removesuffix(".gz")] = gzip.decompress(path.read_bytes())
    offsets = [0]
    for data in files.values():
        offsets.append(offsets[-1] + len(data))
    return [
        ("audiocpp.embedded_files.names", 9, struct.pack("<IQ", 8, len(files)) + b"".join(map(string, files))),
        ("audiocpp.embedded_files.offsets", 9, struct.pack("<IQ", 10, len(offsets))
         + struct.pack(f"<{len(offsets)}Q", *offsets)),
        ("audiocpp.embedded_files.data", 9, struct.pack("<IQ", 0, offsets[-1]) + b"".join(files.values())),
    ]


def validate_layout(selected, arch, vocos):
    manifest = {name: spec for name, spec, *_ in selected}
    if len(manifest) != len(selected):
        raise ValueError("duplicate GGUF tensor name")
    for name, spec in manifest.items():
        if len(name.encode("utf-8")) >= 64:
            raise ValueError(f"{name}: exceeds ggml tensor name capacity")
        if spec["dtype"] not in {"F32", "F16", "BF16"}:
            raise ValueError(f"{name}: non-floating-point tensor {spec['dtype']}")

    required_shapes = {
        "lm.conditioner.embed.weight": [arch["n_bins"] + 1, arch["d_model"]],
        "lm.bos_emb": [LATENT_WIDTH * arch["frames_per_step"]],
        "lm.out_norm.weight": [arch["d_model"]],
        "flow.cond_embed.weight": [arch["flow_dim"], arch["d_model"]],
    }
    for name, expected in required_shapes.items():
        if name not in manifest or manifest[name]["shape"] != expected:
            raise ValueError(f"{name}: required tensor with source shape {expected}")
    counts = {
        "LM": (sum(name.startswith("lm.block.") and name.endswith(".linear2.weight") for name in manifest),
               arch["num_layers"]),
        "flow": (sum(name.startswith("flow.res_blocks.") and name.endswith(".mlp.2.weight") for name in manifest),
                 arch["flow_depth"]),
        "Vocos": (sum(name.endswith(".dwconv.conv.weight") for name in manifest), vocos["num_layers"]),
    }
    for component, (actual, expected) in counts.items():
        if actual != expected:
            raise ValueError(f"{component}: expected {expected} blocks, found {actual}")


def matrix_precision(name, spec, precision):
    if name == "lm.conditioner.embed.weight":
        return "F16"
    if len(spec["shape"]) != 2 or not name.endswith(".weight") or name in F32_PROJECTIONS:
        return spec["dtype"]
    if precision == "f16" or name.startswith("vocos."):
        return "F16"
    if name.startswith(("lm.", "flow.")) and spec["shape"][-1] % 32 == 0:
        return "Q8_0"
    return spec["dtype"]


def retype_matrices(selected, staging, precision):
    import numpy as np

    from gguf_retype import BLOCK, TARGETS, encode, to_f32

    kinds = {"F32": TARGETS["f32"], "F16": TARGETS["f16"], "BF16": TARGETS["bf16"], "Q8_0": TARGETS["q8_0"]}
    result = []
    with staging.open("wb") as staged:
        for name, spec, path, base in selected:
            target = matrix_precision(name, spec, precision)
            if target == spec["dtype"]:
                result.append((name, spec, path, base))
                continue
            begin, end = spec["data_offsets"]
            with path.open("rb") as f:
                f.seek(base + begin)
                raw = f.read(end - begin)
            if len(raw) != end - begin:
                raise ValueError(f"{name}: incomplete checkpoint tensor")
            dims = tuple(reversed(spec["shape"]))
            data = encode(to_f32(np.frombuffer(raw, dtype=np.uint8), kinds[spec["dtype"]], dims), kinds[target])
            block, nbytes = BLOCK[kinds[target]]
            expected = dims[0] * dims[1] // block * nbytes
            if data.nbytes != expected:
                raise ValueError(f"{name}: unexpected {target} size {data.nbytes}, expected {expected}")
            offset = staged.tell()
            staged.write(data.tobytes())
            converted = {**spec, "dtype": target, "data_offsets": [offset, offset + expected]}
            result.append((name, converted, staging, 0))
    return result


def download_snapshot():
    from huggingface_hub import snapshot_download

    return Path(snapshot_download("bgub/pokka", revision=MODEL_REVISION, allow_patterns=[
        MODEL_FILE, "pokka-vocos/*", "pokka-mini-q8/config.json", f"{VOICES_DIR}/voices.json",
        f"{VOICES_DIR}/ATTRIBUTION.md", *(f"{VOICES_DIR}/presets/{voice}.safetensors" for voice in VOICE_SHA256),
        "frontend/frontend-pin.json", "frontend/tokenizer-v5.json", "frontend/assets/*", "LICENSE"]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("snapshot", type=Path, nargs="?", help="local bgub/pokka snapshot; downloaded without one")
    parser.add_argument("output", type=Path, nargs="?", help="output GGUF file")
    parser.add_argument("--precision", choices=tuple(STORAGE_TYPES), default="f32")
    args = parser.parse_args()
    if args.output is None:
        folder = Path(__file__).resolve().parents[1] / "build" / "pokka-mini" / args.precision
        folder.mkdir(parents=True, exist_ok=True)
        args.output = folder / f"pokka-mini-{args.precision}.gguf"
    if args.output.suffix != ".gguf":
        parser.error("output must use the .gguf extension")

    try:
        args.snapshot = args.snapshot or download_snapshot()
        selected = pack_model(args.snapshot)
        voices, registry = pack_voices(args.snapshot)
        kv, arch, vocos = pack_metadata(args.snapshot, registry, args.precision)
        selected.extend(voices)
        validate_layout(selected, arch, vocos)
        if args.precision == "f32":
            write_gguf(args.output, sorted(selected), kv)
        else:
            with tempfile.TemporaryDirectory(dir=args.output.parent, prefix="pokka-matrices-") as temporary:
                staged = retype_matrices(selected, Path(temporary) / "weights.bin", args.precision)
                write_gguf(args.output, sorted(staged), kv, types={**TYPES, "Q8_0": 8})
    except (OSError, ValueError) as exc:
        parser.exit(1, f"{exc}\n")
    print(f"FOLDER: {args.output.parent.resolve()}")


if __name__ == "__main__":
    main()
