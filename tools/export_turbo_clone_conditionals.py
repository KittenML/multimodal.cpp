#!/usr/bin/env python3
"""Convert the publisher Turbo default voice to the C++ ONNX pack format."""

from argparse import ArgumentParser
import json
from pathlib import Path

from chatterbox.tts_turbo import ChatterboxTurboTTS
import torch


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path, help="local publisher Turbo snapshot")
    parser.add_argument("pack", type=Path, help="local Turbo clone ONNX package")
    args = parser.parse_args()
    model = ChatterboxTurboTTS.from_local(args.checkpoint, device="cpu")
    conditions = model.conds
    if conditions is None:
        raise ValueError("the Turbo checkpoint has no default voice conditions")
    with torch.inference_mode():
        floats = {
            "audio_features": model.t3.prepare_conditioning(conditions.t3).float(),
            "speaker_embeddings": conditions.gen["embedding"].float(),
            "speaker_features": conditions.gen["prompt_feat"].float(),
        }
    tokens = conditions.gen["prompt_token"].long()
    length = int(conditions.gen["prompt_token_len"].item())
    if tokens.ndim != 2 or tokens.shape[0] != 1 or length < 1 or length > tokens.shape[1]:
        raise ValueError("unexpected Turbo default speech-token shape")
    ints = {"audio_tokens": tokens[:, :length].contiguous()}
    source = floats | ints
    if not all(torch.isfinite(tensor).all() for tensor in floats.values()):
        raise ValueError("the Turbo default conditions contain nonfinite values")
    result = {
        "format": "chatterboxcpp.speaker_embedding.v1",
        "floats": {name: tensor.flatten().tolist() for name, tensor in floats.items()},
        "ints": {name: tensor.flatten().tolist() for name, tensor in ints.items()},
        "shapes": {name: list(tensor.shape) for name, tensor in source.items()},
    }
    output = args.pack / "default-conditionals.json"
    temporary = output.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(result, separators=(",", ":")) + "\n")
    temporary.replace(output)


if __name__ == "__main__":
    main()
