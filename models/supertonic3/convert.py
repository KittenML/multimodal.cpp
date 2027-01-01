#!/usr/bin/env python3
"""Pack the pinned Supertonic 3 publisher export into a native F32 GGUF."""

import argparse
import hashlib
import json
from pathlib import Path
import tempfile
import unicodedata

import gguf
import numpy as np
import onnx


CHECKPOINT = "3cadd1ee6394adea1bd021217a0e650ede09a323"
SOURCE_URL = f"https://huggingface.co/Supertone/supertonic-3/tree/{CHECKPOINT}"
GRAPHS = {
    "duration_predictor": "c3eb91414d5ff8a7a239b7fe9e34e7e2bf8a8140d8375ffb14718b1c639325db",
    "text_encoder": "c7befd5ea8c3119769e8a6c1486c4edc6a3bc8365c67621c881bbb774b9902ff",
    "vector_estimator": "883ac868ea0275ef0e991524dc64f16b3c0376efd7c320af6b53f5b780d7c61c",
    "vocoder": "085de76dd8e8d5836d6ca66826601f615939218f90e519f70ee8a36ed2a4c4ba",
}
VOICES = {
    "F1": "bbdec6ee00231c2c742ad05483df5334cab3b52fda3ba38e6a07059c4563dbc2",
    "F2": "7c722c6a72707b1a77f035d67f0d1351ba187738e06f7683e8c72b1df3477fc6",
    "F3": "12f6ef2573baa2defa1128069cb59f203e3ab67c92af77b42df8a0e3a2f7c6ab",
    "F4": "c2fa764c1225a76dfc3e2c73e8aa4f70d9ee48793860eb34c295fff01c2e032b",
    "F5": "45966e73316415626cf41a7d1c6f3b4c70dbc1ba2bee5c1978ef0ce33244fc8d",
    "M1": "e35604687f5d23694b8e91593a93eec0e4eca6c0b02bb8ed69139ab2ea6b0a5b",
    "M2": "b76cbf62bac707c710cf0ae5aba5e31eea1a6339a9734bfae33ab98499534a50",
    "M3": "ea1ac35ccb91b0d7ecad533a2fbd0eec10c91513d8951e3b25fbba99954e159b",
    "M4": "ca8eefad4fcd989c9379032ff3e50738adc547eeb5e221b82593a6d7b3bac303",
    "M5": "dd22b92740314321f8ae11c5e87f8dd60d060f15dd3a632b5adf77f471f77af2",
}
STYLES = {"style_ttl": (1, 50, 256), "style_dp": (1, 8, 16)}


def verify_source(path, expected):
    with path.open("rb") as stream:
        actual = hashlib.file_digest(stream, "sha256").hexdigest()
    if actual != expected:
        raise ValueError(f"{path}: expected SHA-256 {expected}, found {actual}")


def add_initializers(writer, directory, graph_name, expected_hash):
    source = directory / f"{graph_name}.onnx"
    verify_source(source, expected_hash)
    graph = onnx.load_model(source, load_external_data=False).graph
    names = []
    for position, tensor in enumerate(graph.initializer):
        if tensor.data_location == onnx.TensorProto.EXTERNAL:
            raise ValueError(f"{source}: external initializer {tensor.name}")
        data = onnx.numpy_helper.to_array(tensor)
        if data.dtype not in (np.float32, np.int64) or data.ndim > 4 or not data.size:
            raise ValueError(f"{source}: unsupported initializer {tensor.name}")
        attention_mask = (
            graph_name == "vector_estimator"
            and tensor.name == "/vector_estimator/vector_field/main_blocks.3/attn/Constant_54_output_0"
            and data.shape == ()
            and np.isneginf(data)
        )
        if data.dtype == np.float32 and not np.isfinite(data).all() and not attention_mask:
            raise ValueError(f"{source}: non-finite initializer {tensor.name}")
        # Full ONNX names can exceed ggml's tensor-name limit.
        key = f"{graph_name}.{position}"
        dtype = gguf.GGMLQuantizationType.I64 if data.dtype == np.int64 else gguf.GGMLQuantizationType.F32
        writer.add_tensor(key, data.reshape(data.shape or (1,)), raw_dtype=dtype)
        names.append(tensor.name)
    writer.add_array(f"supertonic3.{graph_name}.initializers", names)


def add_unicode_normalization(writer):
    decompositions, scalars, classes = [], [], []
    for scalar in range(0x110000):
        if 0xD800 <= scalar <= 0xDFFF:
            continue
        character = chr(scalar)
        decomposed = unicodedata.normalize("NFKD", character)
        if decomposed != character:
            decompositions.append((scalar, len(scalars), len(decomposed)))
            scalars.extend(map(ord, decomposed))
        combining = unicodedata.combining(character)
        if combining:
            classes.append((scalar, combining))
    writer.add_string("supertonic3.unicode_version", unicodedata.unidata_version)
    for name, data in (
        ("unicode_decompositions", decompositions),
        ("unicode_decomposed_chars", scalars),
        ("unicode_combining_classes", classes),
    ):
        writer.add_tensor(name, np.asarray(data, dtype=np.int32), raw_dtype=gguf.GGMLQuantizationType.I32)


def add_frontend(writer, assets):
    directory = assets / "onnx"
    config_path = directory / "tts.json"
    index_path = directory / "unicode_indexer.json"
    verify_source(config_path, "42078d3aef1cd43ab43021f3c54f47d2d75ceb4e75f627f118890128b06a0d09")
    verify_source(index_path, "9bf7346e43883a81f8645c81224f786d43c5b57f3641f6e7671a7d6c493cb24f")
    config = json.loads(config_path.read_text(encoding="utf-8"))
    writer.add_uint32("supertonic3.sample_rate", config["ae"]["sample_rate"])
    writer.add_uint32("supertonic3.base_chunk_size", config["ae"]["base_chunk_size"])
    writer.add_uint32("supertonic3.chunk_compress_factor", config["ttl"]["chunk_compress_factor"])
    writer.add_uint32("supertonic3.latent_dim", config["ttl"]["latent_dim"])
    index = np.asarray(json.loads(index_path.read_text(encoding="utf-8")), dtype=np.int32)
    if index.ndim != 1 or index.size != 65536 or np.any(index >= 8322) or np.any(index < -1):
        raise ValueError("Unsupported publisher Unicode index")
    writer.add_tensor("unicode_indexer", index, raw_dtype=gguf.GGMLQuantizationType.I32)
    add_unicode_normalization(writer)
    writer.add_array("supertonic3.voices", list(VOICES))
    for voice, expected_hash in VOICES.items():
        source = assets / "voice_styles" / f"{voice}.json"
        verify_source(source, expected_hash)
        style = json.loads(source.read_text(encoding="utf-8"))
        for key, shape in STYLES.items():
            values = np.asarray(style[key]["data"], dtype=np.float32).reshape(shape)
            if tuple(style[key]["dims"]) != shape or not np.isfinite(values).all():
                raise ValueError(f"{voice}: invalid {key}")
            writer.add_tensor(f"voice.{voice}.{key}", values)


def convert(assets, output):
    with tempfile.TemporaryDirectory(dir=output.parent, prefix=".supertonic3-") as staging:
        temporary = Path(staging) / output.name
        writer = gguf.GGUFWriter(temporary, "supertonic3")
        writer.add_name("Supertonic 3")
        writer.add_file_type(gguf.LlamaFileType.ALL_F32)
        writer.add_string("general.description", "Converted from Supertone's Supertonic 3 ONNX export to GGUF.")
        writer.add_string("supertonic3.license_text", Path(__file__).with_name("LICENSE.weights").read_text(encoding="utf-8"))
        writer.add_string("general.source.url", SOURCE_URL)
        writer.add_string("general.license", "openrail")
        writer.add_string("general.license.link", f"{SOURCE_URL.rsplit('/tree/', 1)[0]}/blob/{CHECKPOINT}/LICENSE")
        writer.add_string("supertonic3.source_revision", CHECKPOINT)
        writer.add_uint32("supertonic3.layout_version", 2)
        add_frontend(writer, assets)
        for graph, sha256 in GRAPHS.items():
            add_initializers(writer, assets / "onnx", graph, sha256)
        writer.write_header_to_file()
        writer.write_kv_data_to_file()
        writer.write_tensors_to_file()
        writer.close()
        temporary.replace(output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("assets", type=Path, help="Pinned publisher directory with onnx/ and voice_styles/")
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    convert(args.assets, args.output)
