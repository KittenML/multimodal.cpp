#!/usr/bin/env python3
"""Export stock Hindi CTC graphs and the checkpoint's frontend buffers for ort-cpu."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import struct

import numpy as np
import onnx
import torch
from nemo.collections.asr.models import EncDecHybridRNNTCTCBPEModel


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def export_frontend(model, output):
    frontend = model.preprocessor.featurizer
    settings = (frontend.n_fft, frontend.hop_length, frontend.win_length, frontend.nfilt,
                frontend.pad_to, frontend.normalize)
    if settings != (512, 160, 400, 80, 0, "per_feature"):
        raise ValueError(f"unexpected IndicConformer frontend settings: {settings}")
    fft, hop, width, bands, pad, _ = settings
    edge = (fft - width) // 2
    window = np.pad(frontend.window.detach().numpy().astype("<f4"), (edge, edge))
    matrix = frontend.fb.detach().numpy().astype("<f4").reshape(bands, fft // 2 + 1)
    header = b"VCFBANK1" + struct.pack("<6i4f", fft, hop, width, bands, pad, 1,
                                       frontend.preemph, frontend.log_zero_guard_value, 0.0, 1e-5)
    (output / "fbank.bin").write_bytes(header + window.tobytes() + matrix.tobytes())


def export_hindi_tables(model, output):
    vocabulary = list(model.ctc_decoder.vocabulary) + ["<blank>"]
    indices = np.flatnonzero(model.language_masks["hi"])
    if len(indices) != 257 or indices[-1] != len(vocabulary) - 1:
        raise ValueError("unexpected Hindi CTC vocabulary or blank ID")
    tokens = [vocabulary[i].replace("\\", "\\\\").replace("\n", "\\n") for i in indices]
    (output / "vocab_hi.txt").write_text("\n".join(tokens) + "\n", encoding="utf-8")
    (output / "mask_hi.txt").write_text("".join(f"{i}\n" for i in indices), encoding="utf-8")


def model_locations(graph, names):
    model = onnx.load(graph, load_external_data=False)
    if tuple(value.name for value in model.graph.input) != names:
        raise ValueError(f"unexpected model inputs in {graph.name}")
    for initializer in model.graph.initializer:
        for entry in initializer.external_data:
            if entry.key != "location":
                continue
            relative = Path(entry.value)
            resolved = (graph.parent / relative).resolve()
            if relative.is_absolute() or not resolved.is_relative_to(graph.parent) or not resolved.is_file():
                raise ValueError(f"invalid external data location in {graph.name}: {entry.value}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("pack", type=Path)
    parser.add_argument("provenance", type=Path)
    args = parser.parse_args()
    pack = args.pack.resolve()
    assets, tables = pack / "assets", pack / "vc_pack"
    assets.mkdir()
    tables.mkdir()
    provenance = json.loads(args.provenance.read_text(encoding="utf-8"))
    if sha256(args.checkpoint) != provenance["checkpoint"]["sha256"]:
        raise ValueError("upstream checksum mismatch for the public IndicConformer NeMo checkpoint")
    # The pinned publisher archive stores Python metadata alongside its tensors.
    os.environ["TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD"] = "1"
    torch.set_num_threads(3)
    torch.set_num_interop_threads(1)
    model = EncDecHybridRNNTCTCBPEModel.restore_from(str(args.checkpoint), map_location=torch.device("cpu")).cpu().eval()
    export_frontend(model, tables)
    export_hindi_tables(model, tables)
    encoder, ctc = assets / "encoder.onnx", assets / "ctc_decoder.onnx"
    model.encoder.export(str(encoder), onnx_opset_version=17, check_trace=False)
    model.ctc_decoder.export(str(ctc), onnx_opset_version=17, check_trace=False)
    model_locations(encoder, ("audio_signal", "length"))
    model_locations(ctc, ("encoder_output",))
    files = {path.relative_to(pack).as_posix(): sha256(path)
             for directory in (assets, tables) for path in sorted(directory.rglob("*")) if path.is_file()}
    manifest = {"schema": "multimodal.indic.pack.v1", **provenance, "backend": "ort-cpu", "precision": "fp32",
                "encoder": encoder.relative_to(pack).as_posix(), "languages": ["hi"], "decoder": "ctc", "files": files}
    (tables / "pack.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
