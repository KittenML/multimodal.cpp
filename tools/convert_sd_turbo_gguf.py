#!/usr/bin/env python3
"""Convert the pinned Stability AI SD Turbo FP16 Diffusers weights to component GGUFs."""
import argparse
import hashlib
import json
from pathlib import Path

from convert_qwen_image_gguf import convert_tensors, safetensors_tensors

SOURCE = "https://huggingface.co/stabilityai/sd-turbo"
REVISION = "b261bac6fd2cf515557d5d0707481eafa0485ec2"
COMPONENTS = {
    "text_encoder": ("text_encoder/model.fp16.safetensors",
                     "bc1827c465450322616f06dea41596eac7d493f4e95904dcb51f0fc745c4e13f", 372),
    "unet": ("unet/diffusion_pytorch_model.fp16.safetensors",
             "40ec400881e27d1376c7c95c5bd495f407b33756e80eb6365e301c33a07af6e5", 686),
    "vae": ("vae/diffusion_pytorch_model.fp16.safetensors",
            "3e4c08995484ee61270175e9e7a072b66a6e4eeb5f0c266667fe1f45b90daf9a", 248),
}


def sha256(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def convert_pack(source, output):
    components = {}
    for component, (relative_path, expected_digest, expected_count) in COMPONENTS.items():
        path = source / relative_path
        if sha256(path) != expected_digest:
            raise ValueError(f"{relative_path}: SHA-256 mismatch for publisher revision {REVISION}")
        # Keep names within GGML_MAX_NAME. Expand tr_blocks to recover the publisher name.
        tensors = sorted((name.replace(".transformer_blocks.", ".tr_blocks."), *spec)
                         for name, *spec in safetensors_tensors(path))
        names = {tensor[0] for tensor in tensors}
        if len(tensors) != expected_count or len(names) != expected_count:
            raise ValueError(f"{relative_path}: unexpected tensor count or duplicate names")
        if any(dtype != "F16" or not 1 <= len(shape) <= 4 for _, dtype, shape, *_ in tensors):
            raise ValueError(f"{relative_path}: expected rank 1 to 4 FP16 tensors")
        components[component] = tensors

    # A fresh directory keeps a failed or repeated conversion from replacing verified artifacts.
    output.mkdir()
    manifest = {}
    for component, tensors in components.items():
        relative_path, digest, _ = COMPONENTS[component]
        destination = output / f"sd-turbo-{component}-f16.gguf"
        metadata = (
            ("general.architecture", "sd-turbo"),
            ("sd_turbo.component", component),
            ("general.source.url", SOURCE),
            ("general.source.revision", REVISION),
            ("sd_turbo.source.file", relative_path),
            ("sd_turbo.source.sha256", digest),
            ("sd_turbo.converter.version", "1"),
        )
        count = convert_tensors(tensors, destination, metadata)
        manifest[destination.name] = {"tensors": count, "sha256": sha256(destination)}

    (output / "conversion.json").write_text(json.dumps({
        "source": SOURCE, "revision": REVISION, "converter_version": 1, "precision": "F16",
        "distribution": "pending license review", "outputs": manifest,
    }, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="directory containing the pinned Diffusers components")
    parser.add_argument("output", type=Path, help="new directory for GGUF weights and conversion manifest")
    args = parser.parse_args()
    try:
        convert_pack(args.source, args.output)
    except (OSError, ValueError) as error:
        parser.exit(1, f"{error}\n")
