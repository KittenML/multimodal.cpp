#!/usr/bin/env python3
"""Extract the embedded tokenizer from the pinned LTX-2.5 Gemma 4 safetensor."""
from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path
import struct

TOKENIZER_SHA256 = "cc8d3a0ce36466ccc1278bf987df5f71db1719b9ca6b4118264f45cb627bfe0f"


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("tokenizer", type=Path)
    args = parser.parse_args()
    with args.model.open("rb") as source:
        size, = struct.unpack("<Q", source.read(8))
        table = json.loads(source.read(size))
        info = table["tokenizer_json"]
        begin, end = info["data_offsets"]
        if info["dtype"] != "U8" or not 0 < end - begin <= 35_000_000:
            raise ValueError("invalid LTX-2.5 Gemma 4 tokenizer tensor")
        source.seek(8 + size + begin)
        data = source.read(end - begin)
    digest = sha256(data).hexdigest()
    if digest != TOKENIZER_SHA256:
        raise ValueError(f"tokenizer SHA256 {digest} differs from the pinned publisher asset")
    args.tokenizer.write_bytes(data)
    print(f"{digest}  {args.tokenizer}")


if __name__ == "__main__":
    main()
