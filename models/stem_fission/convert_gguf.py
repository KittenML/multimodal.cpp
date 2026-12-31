#!/usr/bin/env python3
"""The two Stem Fission v1-Small checkpoints of facebook/stem-fission as two F32 GGUF files.

    convert_gguf.py ENCODER.pt SEPARATOR.pt OUTPUT_DIR

Tensors keep the publisher's state_dict names and values. Needs torch and gguf.
"""
import argparse
import hashlib
from pathlib import Path

import gguf
import torch

PINNED = {
    "encoder": "da2aaa09c546e89a4cb7329797e0dc8c7430befb42652e62fe184f6b71b3ceee",
    "separator": "967e9642af28005e741453542be00846cccb0dbd58bff67c0164514f60ebcef3",
}


def sha256(path):
    with open(path, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("encoder", type=Path)
    parser.add_argument("separator", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    sources = {"encoder": args.encoder, "separator": args.separator}
    for role, path in sources.items():
        if sha256(path) != PINNED[role]:
            parser.error(f"{path} is not the v1-Small {role} checkpoint this converter was written for")
    join = hashlib.sha256((PINNED["encoder"] + PINNED["separator"]).encode()).hexdigest()
    args.output.mkdir(parents=True, exist_ok=True)
    for role, path in sources.items():
        state = torch.load(path, map_location="cpu", weights_only=True)
        out = args.output / f"stem-fission-v1-small-{role}-f32.gguf"
        writer = gguf.GGUFWriter(str(out), "stem_fission")
        writer.add_string("stem_fission.identity.component", role)
        writer.add_string("stem_fission.identity.state_join_sha256", join)
        writer.add_string("general.license", "mit")
        for name, tensor in state.items():
            writer.add_tensor(name, tensor.float().numpy())
        writer.write_header_to_file()
        writer.write_kv_data_to_file()
        writer.write_tensors_to_file()
        writer.close()
        dtypes = sorted({str(t.dtype) for t in state.values()})
        print(f"{out.name} tensors={len(state)} source_dtypes={dtypes} bytes={out.stat().st_size} sha256={sha256(out)}")


if __name__ == "__main__":
    main()
