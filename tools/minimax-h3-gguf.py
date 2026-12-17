#!/usr/bin/env python3
"""Write the MiniMax-H3-Image GGUF pack from the publisher Safetensors checkpoint.

Lossless: every BF16/F32 payload is copied byte for byte (no dtype change), with tensors of
more than four axes folded into GGML's fourth axis exactly as the native Safetensors loader does.
Usage: minimax-h3-gguf.py PUBLISHER_ROOT PACK_ROOT
"""
from pathlib import Path
import json
import math
import shutil
import struct
import sys

COMPONENTS = (("text_encoder", "model.safetensors.index.json"),
              ("transformer_diffusers", "diffusion_pytorch_model.safetensors.index.json"),
              ("vae_diffusers", "diffusion_pytorch_model.safetensors"))
TOKENIZER = "tokenizer/tokenizer.json"
CONFIGS = ("vae_diffusers/config.json", "transformer_diffusers/config.json",
           "text_encoder/config.json", "model_index.json")
GGML_TYPES = {"BF16": 30, "F32": 0}
ALIGNMENT = 32
REVISION = "8ced60068623def5b74b4d10558117cb61d6482d"
# ICU Split pattern from tokenizer/tokenizer.json at REVISION.
SPLIT_PATTERN = (
    r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}|"
    r" ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+"
)


def text(value):
    data = value.encode()
    return struct.pack("<Q", len(data)) + data


def json_number(value):
    number = float(value)
    if not math.isfinite(number):
        raise ValueError("non-finite JSON number")
    return number


def json_integer(value):
    json_number(value)
    return int(value)


def json_object(pairs):
    # Validate strings before duplicate keys are discarded, as the native parser does.
    def validate(value):
        if isinstance(value, str):
            value.encode("utf-8")
        elif isinstance(value, list):
            for item in value:
                validate(item)
    for key, value in pairs:
        validate(key)
        validate(value)
    return dict(pairs)


def read_tokenizer(path):
    try:
        raw = path.read_bytes()
        # Match the native JSON reader, including its optional UTF-8 BOM.
        config = json.loads(raw.decode("utf-8-sig"), parse_constant=json_number,
                            parse_float=json_number, parse_int=json_integer, object_pairs_hook=json_object)
        model = config["model"]
        if (model["type"] != "BPE" or model["dropout"] is not None or model["unk_token"] is not None
                or model.get("byte_fallback", False) is not False or model.get("ignore_merges", False) is not False
                or model["continuing_subword_prefix"] not in (None, "")
                or model["end_of_word_suffix"] not in (None, "")):
            raise ValueError("expected the native byte-level BPE model")
        pre = config["pre_tokenizer"]
        split, byte_level = pre["pretokenizers"]
        pattern = split["pattern"]["Regex"]
        if (config["normalizer"]["type"] != "NFC" or pre["type"] != "Sequence"
                or split["type"] != "Split" or split["behavior"] != "Isolated" or split["invert"] is not False
                or byte_level["type"] != "ByteLevel" or byte_level["add_prefix_space"] is not False
                or byte_level["use_regex"] is not False):
            raise ValueError("expected NFC normalization and isolated Split followed by ByteLevel")
        if pattern != SPLIT_PATTERN:
            raise ValueError(f"expected the pinned MiniMax-H3-Image Split pattern from {REVISION}")

        vocab = model["vocab"]
        if not isinstance(vocab, dict) or any(type(i) is not int or not 0 <= i < 2**31 for i in vocab.values()):
            raise ValueError("expected model.vocab with nonnegative 32-bit token IDs")
        replacement = 256
        for byte in range(256):
            if 33 <= byte <= 126 or 161 <= byte <= 172 or byte >= 174:
                symbol = chr(byte)
            else:
                symbol = chr(replacement)
                replacement += 1
            if symbol not in vocab:
                raise ValueError(f"model.vocab is missing the symbol for byte {byte}")

        if not isinstance(model["merges"], list):
            raise ValueError("expected a model.merges array")
        for index, pair in enumerate(model["merges"]):
            if isinstance(pair, str):
                pair = pair.split(" ")
            if (not isinstance(pair, list) or len(pair) != 2
                    or any(not isinstance(part, str) or not part or part not in vocab for part in pair)
                    or "".join(pair) not in vocab):
                raise ValueError(f"invalid model.merges entry {index}")

        if not isinstance(config["added_tokens"], list):
            raise ValueError("expected an added_tokens array")
        for token in config["added_tokens"]:
            if (not isinstance(token["content"], str) or not token["content"]
                    or type(token["id"]) is not int or not 0 <= token["id"] < 2**31
                    or any(token[flag] is not False for flag in ("normalized", "single_word", "lstrip", "rstrip"))):
                raise ValueError("invalid or unsupported added token")
        return raw
    except (UnicodeError, json.JSONDecodeError) as error:
        raise SystemExit(f"{path}: invalid tokenizer: expected UTF-8 JSON ({error})") from None
    except (OSError, KeyError, TypeError, ValueError) as error:
        raise SystemExit(f"{path}: invalid tokenizer: {error}") from None


def tensors(directory, entry):
    if entry.endswith(".json"):
        files = sorted(set(json.loads((directory / entry).read_text())["weight_map"].values()))
    else:
        files = [entry]
    for name in files:
        path = directory / name
        with path.open("rb") as source:
            size = struct.unpack("<Q", source.read(8))[0]
            header = json.loads(source.read(size))
        for key, info in header.items():
            if key == "__metadata__" or info["dtype"] not in GGML_TYPES:
                continue  # the native loader ignores other dtypes too
            shape = info["shape"]
            assert shape, f"scalar tensor {key}"
            if len(shape) > 4:
                folded = 1
                for extent in shape[:-3]:
                    folded *= extent
                shape = [folded, *shape[-3:]]
            start, end = info["data_offsets"]
            yield key, GGML_TYPES[info["dtype"]], shape[::-1], path, 8 + size + start, end - start


def write(directory, entry, output, component):
    rows = sorted(tensors(directory, entry))
    assert len({row[0] for row in rows}) == len(rows), "duplicate tensor names"
    kv = [("general.architecture", "minimax-h3-image"), ("minimax_h3.component", component),
          ("minimax_h3.source_revision", REVISION)]
    header = b"GGUF" + struct.pack("<IQQ", 3, len(rows), len(kv))
    for key, value in kv:
        header += text(key) + struct.pack("<I", 8) + text(value)
    offset = 0
    for name, kind, ne, _, _, nbytes in rows:
        header += text(name) + struct.pack("<I", len(ne)) + struct.pack(f"<{len(ne)}Q", *ne)
        header += struct.pack("<IQ", kind, offset)
        offset += nbytes + (-nbytes % ALIGNMENT)
    partial = output.with_suffix(".partial")
    with partial.open("wb") as target:
        target.write(header + b"\0" * (-len(header) % ALIGNMENT))
        buffer = bytearray(64 << 20)
        for name, _, _, path, start, nbytes in rows:
            with path.open("rb") as source:
                source.seek(start)
                remaining = nbytes
                while remaining:
                    view = memoryview(buffer)[:min(remaining, len(buffer))]
                    read = source.readinto(view)
                    if not read:
                        raise ValueError(f"truncated tensor {name} in {path}")
                    target.write(view[:read])
                    remaining -= read
            target.write(b"\0" * (-nbytes % ALIGNMENT))
    partial.rename(output)
    return {"component": component, "tensors": len(rows), "bytes": output.stat().st_size}


def main():
    source, pack = (Path(arg) for arg in sys.argv[1:3])
    tokenizer = read_tokenizer(source / TOKENIZER)
    report = []
    for component, entry in COMPONENTS:
        (pack / component).mkdir(parents=True, exist_ok=True)
        output = pack / component / "model.gguf"
        if not output.exists():
            report.append(write(source / component, entry, output, component))
    for name in CONFIGS:
        if (source / name).exists():
            (pack / name).parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(source / name, pack / name)
    (pack / TOKENIZER).parent.mkdir(parents=True, exist_ok=True)
    (pack / TOKENIZER).write_bytes(tokenizer)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
