"""Golden check for a local conversion of the pinned full or Nano publisher checkpoint.

Run with the publisher snapshot directory and the converted GGUF path.
"""

import argparse
import json
import math
import struct
from pathlib import Path


def unpack(stream, fmt):
    return struct.unpack("<" + fmt, stream.read(struct.calcsize("<" + fmt)))


def read_string(stream):
    size, = unpack(stream, "Q")
    return stream.read(size).decode("utf-8")


def check(assets, gguf, expected_count):
    with (assets / "model.safetensors").open("rb") as source, gguf.open("rb") as converted:
        header_size, = unpack(source, "Q")
        source_header = json.loads(source.read(header_size))
        scale = int(source_header.pop("__metadata__")["residual_stream_scale"])
        weights = {name: spec for name, spec in source_header.items()
                   if not name.endswith(".num_batches_tracked")}

        assert converted.read(4) == b"GGUF"
        version, count, metadata_count = unpack(converted, "IQQ")
        assert (version, count, len(weights)) == (3, expected_count, expected_count)
        metadata = {}
        for _ in range(metadata_count):
            key = read_string(converted)
            kind, = unpack(converted, "I")
            assert key not in metadata and kind in (4, 8)
            metadata[key] = unpack(converted, "I")[0] if kind == 4 else read_string(converted)
        assert metadata["general.architecture"] == "cohere_asr_v2"
        assert metadata["cohere_asr_v2.residual_stream_scale"] == scale == 64
        assert metadata["general.alignment"] == 32
        for key, filename in {
            "cohere_asr_v2.config": "config.json",
            "cohere_asr_v2.processor": "processor_config.json",
            "cohere_asr_v2.generation": "generation_config.json",
            "tokenizer.huggingface.json": "tokenizer.json",
            "cohere_asr_v2.tokenizer_config": "tokenizer_config.json",
            "cohere_asr_v2.alignment_tokenizer": "alignment_tokenizer/tokenizer.json",
            "cohere_asr_v2.alignment_tokenizer_config": "alignment_tokenizer/tokenizer_config.json",
        }.items():
            assert metadata[key].encode("utf-8") == (assets / filename).read_bytes(), key

        ranges = []
        next_offset = 0
        for _ in range(count):
            name = read_string(converted)
            rank, = unpack(converted, "I")
            assert 1 <= rank <= 4, name
            dims = unpack(converted, f"{rank}Q")
            dtype, offset = unpack(converted, "IQ")
            spec = weights.pop(name)
            begin, end = spec["data_offsets"]
            assert dims == tuple(reversed(spec["shape"])), name
            assert spec["dtype"] == "BF16" and dtype == 30, name
            assert end - begin == 2 * math.prod(dims) and offset == next_offset, name
            ranges.append((name, begin, end, offset))
            next_offset += end - begin + (-(end - begin) % 32)
        assert not weights
        data_start = converted.tell() + (-converted.tell() % 32)
        assert gguf.stat().st_size == data_start + next_offset
        for name, begin, end, offset in ranges:
            source.seek(8 + header_size + begin)
            converted.seek(data_start + offset)
            remaining = end - begin
            while remaining:
                n = min(remaining, 4 << 20)
                original = source.read(n)
                assert len(original) == n and converted.read(n) == original, name
                remaining -= n
    print(f"PASS: {count} GGUF tensors match the publisher layout and bytes")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("assets", type=Path)
    parser.add_argument("gguf", type=Path)
    parser.add_argument("--variant", choices=("full", "nano"), default="full")
    args = parser.parse_args()
    check(args.assets, args.gguf, 915 if args.variant == "nano" else 1779)
