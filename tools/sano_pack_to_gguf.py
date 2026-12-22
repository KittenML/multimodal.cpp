#!/usr/bin/env python3
"""One GGUF from a Sano CUDA pack directory (weights.fp16.bin, index.tsv, phonemes.tsv, config.tsv).

  python3 tools/sano_pack_to_gguf.py PACK_DIR OUT.gguf

Tensor bytes are unchanged; the phoneme and config tables are stored as string KVs.
"""

import struct
import sys
from pathlib import Path

ALIGN = 32


def string(text):
    data = text.encode()
    return struct.pack("<Q", len(data)) + data


def main():
    if len(sys.argv) != 3:
        raise SystemExit(__doc__)
    src, out = Path(sys.argv[1]), Path(sys.argv[2])
    blob = (src / "weights.fp16.bin").read_bytes()
    infos, data = [], bytearray()
    for line in (src / "index.tsv").read_text().splitlines():
        if not line:
            continue
        name, _, dims, offset, nbytes = line.split("\t")
        shape = [int(d) for d in dims.split(",")]
        offset, nbytes = int(offset), int(nbytes)
        count = 1
        for d in shape:
            count *= d
        if nbytes != 2 * count or offset + nbytes > len(blob) or len(shape) > 4:
            raise SystemExit(f"{name}: bad tensor extent")
        infos.append(string(name) + struct.pack(f"<I{len(shape)}QIQ", len(shape), *reversed(shape), 1, len(data)))
        data += blob[offset:offset + nbytes] + bytes(-nbytes % ALIGN)
    kv = [string("general.architecture") + struct.pack("<I", 8) + string("sano")]
    kv += [string(f"sano.{t}") + struct.pack("<I", 8) + string((src / f"{t}.tsv").read_text()) for t in ("phonemes", "config")]
    head = b"".join([b"GGUF" + struct.pack("<IQQ", 3, len(infos), len(kv))] + kv + infos)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_bytes(head + bytes(-len(head) % ALIGN) + data)
    print(f"{out.name}: {len(infos)} tensors, {out.stat().st_size} bytes")


if __name__ == "__main__":
    main()
