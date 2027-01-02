#!/usr/bin/env python3
"""Convert the pinned tiny-voca checkpoint and its dizione assets to F32 GGUF."""

import argparse
import hashlib
import json
from pathlib import Path
import struct
import tempfile

from safetensors_to_gguf import ALIGN, string, tensors, write_gguf

REPO = "n4ze3m/tiny-voca"
REVISION = "5fe06641d0afecb3c04bc9faca2cf64d9b2b1600"
PUBLISHER = "e9965de36e9e869b2b25746736dfbfbc4cf47a79"
DIZIONE = "8cd889e4de7be6bd1dd2e6891344a0729fa14dd4"
DIZIONE_TABLES = {
    "abbreviations.txt": "89064821a56c06aa38756642b9774b561edc53399b433f2b2dbc07156c6df2f7",
    "chat.txt": "6b8e80ffca0c15917aff103d5805a0a62b43d7e3fbce5a7c9a4ca0b707eec1ce",
    "endings.txt": "ce4ab4798e96b6adec09d3bd5d1d0413976460cb8d02092377d67bd18f34d9c3",
    "exceptions.txt": "978f6687c0c919b59ef391f29d64d2f82ef43d37150ef4b5a88a6c9394c1fcbd",
    "function_words.txt": "d74956771ca5dcd8247b2eb9c2ceadcf525ad3e6df621361071a3e1ee6f9e148",
    "homograph_rules.txt": "7971282ac2f3ed80934881f4c9f9a2348b2f1e7634df6947cb5f1847a87782ec",
    "letters.txt": "1cb533378c70c437b952b3938df48f5e94e18187bf612f4881b339ccf5b06882",
    "phrases.txt": "9cd5e6b2ed62cfe838738aae88287a163055ae09493a56568ccdd9daab9183bd",
    "units.txt": "b1ebe3d00c9da9579e9d6dcef6cd6a843505c82f1553fa7ec111a740b7a06e5a",
}
INPUTS = {
    "tiny-voca.pt": "ebb22871524c5732520fb1652e6aefcec708a7452e83bdd00adcf6181db5ef70",
    "config.json": "27bcbf322fc428581f0e959be1c141dd7751c61f4fed5eded326e779b215f69c",
    "LICENSE": "cfc7749b96f63bd31c3c42b5c471bf756814053e847c10f3eb003417bc523d30",
    "phonemizer/g2p.npz": "eb3fd519ff00e72d850928d2fccb968adc36134bca2f3bda09de7e794c2ed01b",
    "phonemizer/align.json": "864763dbd558a864950266b2c30627f1cad203e75062ee842ee63c653e823b75",
    "phonemizer/g2p.json": "c518fd839ea0109c0b2b4f778c17506bf0d7653557b8b8c97a4c8dd9883d4432",
    "phonemizer/homographs.json": "9c3a96fcdf79fa27d1b3686dc6a507c37e4f754966928608ee9ddb617ba39192",
    "phonemizer/lexicon.json": "4d67c1f94b86405a5b8766fb13b8cd92a1371204767dd709582a337e8e0ab334",
    "phonemizer/lexicon.tsv": "3fc930345c6b3cabc533981c4b212fa309eec83913fcdbd42919338270d64b06",
    "phonemizer/sources.json": "f4c54924d30a5bc0bc1e3d7b058adb924484b3fab8541bc8d8bcecfb028fdbad",
    "phonemizer/LICENSE.cmudict": "bd4ce8e44170a5f9f481310ca85c51de3c4f851a65e679b40e603b143bd3542a",
    "phonemizer/LICENSE.homograph-data": "cfc7749b96f63bd31c3c42b5c471bf756814053e847c10f3eb003417bc523d30",
}


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def load_source(snapshot):
    import numpy as np
    import torch

    checkpoint = torch.load(snapshot / "tiny-voca.pt", map_location="cpu", weights_only=True)
    if checkpoint["format_version"] != 4:
        raise ValueError("Unexpected tiny-voca checkpoint format")

    model = {f"model.{name}": weight.detach().numpy() for name, weight in checkpoint["model"].items()}
    with np.load(snapshot / "phonemizer/g2p.npz", allow_pickle=False) as data:
        g2p = {f"g2p.{name}": data[name] for name in data.files}
    if len(model) != 184 or sum(array.size for array in model.values()) != 4_537_291 or len(g2p) != 20:
        raise ValueError("Unexpected tiny-voca checkpoint tensor census")

    arrays = {}
    for name, array in sorted({**model, **g2p}.items()):
        if array.dtype != np.dtype("float32") or array.ndim not in (1, 2, 3, 4) or not array.size:
            raise ValueError(f"Unsupported tensor in tiny-voca F32 pack: {name}: {array.shape} {array.dtype}")
        if len(name.encode()) >= 64:
            raise ValueError(f"Tensor name exceeds ggml's limit: {name}")
        arrays[name] = np.ascontiguousarray(array, dtype="<f4")
    return checkpoint["config"], checkpoint["frontend"], arrays


def load_dizione_tables(directory):
    properties = {}
    for name, expected in DIZIONE_TABLES.items():
        data = (directory / name).read_bytes()
        if hashlib.sha256(data).hexdigest() != expected:
            raise ValueError(f"Dizione source table digest mismatch: {name}")
        properties[f"tiny-voca.dizione.table.{name}"] = data.decode("utf-8")
    return properties


def metadata(snapshot, config, frontend, dizione_tables):
    entries = [
        ("general.alignment", 4, struct.pack("<I", ALIGN)),
        ("general.file_type", 4, struct.pack("<I", 0)),
        ("tiny-voca.sampling_rate", 4, struct.pack("<I", 24000)),
    ]
    properties = {
        "general.architecture": "tiny-voca",
        "general.name": "tiny-voca",
        "general.license": "apache-2.0",
        "general.source.url": f"https://huggingface.co/{REPO}/tree/{REVISION}",
        "tiny-voca.checkpoint.sha256": INPUTS["tiny-voca.pt"],
        "tiny-voca.source_revision": REVISION,
        "tiny-voca.publisher_revision": PUBLISHER,
        "tiny-voca.dizione_revision": DIZIONE,
        "tiny-voca.model_config.json": json.dumps(config, sort_keys=True, separators=(",", ":")),
        "tiny-voca.frontend_identity.json": json.dumps(frontend, sort_keys=True, separators=(",", ":")),
    }
    for name in INPUTS:
        if not name.endswith((".pt", ".npz")):
            properties[f"tiny-voca.asset.{name.replace('/', '.')}"] = (snapshot / name).read_bytes().decode("utf-8")
    properties.update(dizione_tables)
    return entries + [(key, 8, string(value)) for key, value in sorted(properties.items())]


def verify_pack(pack, arrays, dizione_tables):
    from gguf import GGUFReader

    reader = GGUFReader(str(pack))
    tensors_by_name = {tensor.name: tensor for tensor in reader.tensors}
    if set(tensors_by_name) != set(arrays):
        raise ValueError("Tiny-voca GGUF tensor names differ from source")
    for name, expected in arrays.items():
        tensor = tensors_by_name[name]
        if (list(tensor.shape) != list(reversed(expected.shape))
                or tensor.tensor_type.value != 0 or tensor.data.tobytes() != expected.tobytes()):
            raise ValueError(f"Tiny-voca GGUF changed {name}")
    for key, value in dizione_tables.items():
        field = reader.get_field(key)
        if field is None or field.parts[field.data[0]].tobytes() != value.encode("utf-8"):
            raise ValueError(f"Tiny-voca GGUF changed {key}")


def convert(snapshot, output, receipt, dizione_directory=None):
    from safetensors.numpy import save_file

    if output.exists():
        raise FileExistsError(output)
    for name, expected in INPUTS.items():
        if digest(snapshot / name) != expected:
            raise ValueError(f"Tiny-voca source digest mismatch: {name}")

    dizione_tables = load_dizione_tables(dizione_directory) if dizione_directory else {}
    config, frontend, arrays = load_source(snapshot)
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".tiny-voca-", dir=output.parent) as stage:
        checkpoint = Path(stage) / "model.safetensors"
        packed = Path(stage) / output.name
        save_file(arrays, str(checkpoint))
        write_gguf(packed, sorted(tensors(checkpoint)), metadata(snapshot, config, frontend, dizione_tables))
        verify_pack(packed, arrays, dizione_tables)
        packed.replace(output)
    report = {
        "model_revision": REVISION,
        "source_sha256": INPUTS,
        "output_bytes": output.stat().st_size,
        "output_sha256": digest(output),
        "verified_tensors": len(arrays),
    }
    if dizione_tables:
        report["dizione_source_revision"] = DIZIONE
        report["dizione_table_sha256"] = DIZIONE_TABLES
    receipt.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("snapshot", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("receipt", type=Path)
    parser.add_argument("--dizione-tables", type=Path, help="Pinned Dizione src/dizione/data directory for offline text assets")
    args = parser.parse_args()
    convert(args.snapshot, args.output, args.receipt, args.dizione_tables)
