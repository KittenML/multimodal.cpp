#!/usr/bin/env python3
"""Convert the pinned Qwen3-ForcedAligner-0.6B checkpoint to GGUF (needs numpy).

  convert_qwen3_aligner_gguf.py CHECKPOINT KOREAN NAGISA OUT.gguf [--precision f32|f16|bf16|q8_0]
CHECKPOINT is https://huggingface.co/Qwen/Qwen3-ForcedAligner-0.6B at the revision below. KOREAN is korean_dict_jieba.dict of
the publisher's qwen-asr 0.0.6 package, and NAGISA the data folder of nagisa 0.2.11, which that package splits Japanese with.

The publisher stores every weight in BF16, and so does the f32 pack: its mark tells the runner to compute in FP32 with them.
The other precisions store the matrices in that type, with F16 for the convolutions of q8_0. Norms and biases are always F32. The pack also carries the word splitters'
dictionaries, the tokenizer's merges and the Unicode tables that Python's str methods use, as sorted tables.
"""
import argparse
import gzip
import hashlib
import json
import pickle
import struct
import sys
import unicodedata
from pathlib import Path

from safetensors_to_gguf import ALIGN, TYPES, string, write_gguf

CONVERTER_VERSION = "1"
PRECISIONS = ("f32", "f16", "bf16", "q8_0")
GGML_TYPES = {**TYPES, "Q8_0": 8, "I32": 26}
REVISION = "c7cbfc2048c462b0d63a45797104fc9db3ad62b7"
SHA256 = {
    "model.safetensors": "47831d0e82f96b20e9034dba01a075ee06436654719f6a68289e49f1b65ce0e7",
    "korean_dict_jieba.dict": "cc157a9ab78f92bf11ed98a69b285768d6627cf5cd57a581e6c06693effce37d",
    "nagisa_v001.dict": "968ac9e6c7a53051ef24d8561673dd31de81b2feb9b5bff01b1d3b6b2473113c",
    "nagisa_v001.model": "9db9abc06a927c56e18af8d485e20a14908138752be459a83f0dc7ac85368c1b",
}
AUDIO_LAYERS, TEXT_LAYERS, WIDTH = 24, 28, 1024
# The runner's sizes are compiled in, so any other value is a different model.
AUDIO = dict(d_model=WIDTH, encoder_layers=AUDIO_LAYERS, encoder_attention_heads=16, encoder_ffn_dim=4096, num_mel_bins=128,
             n_window=50, n_window_infer=800, output_dim=WIDTH, activation_function="gelu", downsample_hidden_size=480)
TEXT = dict(hidden_size=WIDTH, num_hidden_layers=TEXT_LAYERS, num_attention_heads=16, num_key_value_heads=8, head_dim=128,
            intermediate_size=3072, rms_norm_eps=1e-6, rope_theta=1000000, vocab_size=152064, hidden_act="silu")
TOKENS = {"<|audio_start|>": 151669, "<|audio_end|>": 151670, "<|audio_pad|>": 151676, "<timestamp>": 151705}


def expect(source, values, wanted):
    for key, value in wanted.items():
        if values.get(key) != value:
            raise ValueError(f"{source}: {key} is {values.get(key)!r}, this runner supports {value!r}")


def check(path):
    with path.open("rb") as stream:
        found = hashlib.file_digest(stream, "sha256").hexdigest()
    if SHA256[path.name] != found:
        raise ValueError(f"{path.name}: SHA-256 {found}, expected {SHA256[path.name]}")
    return found


class Checkpoint:
    """The BF16 tensors of a safetensors file as F32 arrays, each checked for its shape and read once."""

    def __init__(self, path):
        import numpy as np
        self.data = np.memmap(path, "u1", "r")
        size, = struct.unpack("<Q", self.data[:8].tobytes())
        self.header = json.loads(self.data[8:8 + size].tobytes())
        self.header.pop("__metadata__", None)
        self.base = 8 + size

    def __call__(self, name, *shape):
        spec = self.header.pop(name)
        if spec["dtype"] != "BF16" or tuple(spec["shape"]) != shape:
            raise ValueError(f"{name}: {spec['dtype']} {spec['shape']}, expected BF16 {shape}")
        begin, end = spec["data_offsets"]
        half = self.data[self.base + begin:self.base + end].view("<u2")
        return (half.astype("<u4") << 16).view("<f4").reshape(shape)


def model_tensors(take):
    """(name, F32 array, whether the pack's precision applies). Projections that read the same input become one matrix."""
    import numpy as np
    a = "thinker.audio_tower."

    def linear(old, new, rows, columns):
        yield f"{new}.weight", take(f"{old}.weight", rows, columns), True
        yield f"{new}.bias", take(f"{old}.bias", rows), False

    def norm(old, new):
        yield f"{new}.weight", take(f"{old}.weight", WIDTH), False
        yield f"{new}.bias", take(f"{old}.bias", WIDTH), False

    for i, channels in enumerate((1, 480, 480)):
        yield f"a.conv.{i}.weight", take(f"{a}conv2d{i + 1}.weight", 480, channels, 3, 3), True
        yield f"a.conv.{i}.bias", take(f"{a}conv2d{i + 1}.bias", 480), False
    yield "a.conv_out.weight", take(f"{a}conv_out.weight", WIDTH, 7680), True
    for i in range(AUDIO_LAYERS):
        old, new = f"{a}layers.{i}.", f"a.blk.{i}."
        yield from norm(f"{old}self_attn_layer_norm", f"{new}attn_norm")
        for part, square in (("weight", (WIDTH, WIDTH)), ("bias", (WIDTH,))):
            yield f"{new}attn_qkv.{part}", np.concatenate([take(f"{old}self_attn.{x}_proj.{part}", *square) for x in "qkv"]), part == "weight"
        yield from linear(f"{old}self_attn.out_proj", f"{new}attn_out", WIDTH, WIDTH)
        yield from norm(f"{old}final_layer_norm", f"{new}ffn_norm")
        yield from linear(f"{old}fc1", f"{new}ffn_up", 4096, WIDTH)
        yield from linear(f"{old}fc2", f"{new}ffn_down", WIDTH, 4096)
    yield from norm(f"{a}ln_post", "a.post_norm")
    yield from linear(f"{a}proj1", "mm.0", WIDTH, WIDTH)
    yield from linear(f"{a}proj2", "mm.1", WIDTH, WIDTH)
    for i in range(TEXT_LAYERS):
        old, new = f"thinker.model.layers.{i}.", f"blk.{i}."
        yield f"{new}attn_norm.weight", take(f"{old}input_layernorm.weight", WIDTH), False
        yield f"{new}attn_qkv.weight", np.concatenate([take(f"{old}self_attn.{x}_proj.weight", rows, WIDTH)
                                                       for x, rows in (("q", 2048), ("k", 1024), ("v", 1024))]), True
        # One row for each of the 16 query heads and the 8 key heads.
        q, k = (take(f"{old}self_attn.{x}_norm.weight", 128) for x in "qk")
        yield f"{new}attn_qk_norm.weight", np.concatenate((np.tile(q, (16, 1)), np.tile(k, (8, 1)))), False
        yield f"{new}attn_output.weight", take(f"{old}self_attn.o_proj.weight", WIDTH, 2048), True
        yield f"{new}ffn_norm.weight", take(f"{old}post_attention_layernorm.weight", WIDTH), False
        yield f"{new}ffn_gate_up.weight", np.concatenate([take(f"{old}mlp.{x}_proj.weight", 3072, WIDTH) for x in ("gate", "up")]), True
        yield f"{new}ffn_down.weight", take(f"{old}mlp.down_proj.weight", WIDTH, 3072), True
    yield "output_norm.weight", take("thinker.model.norm.weight", WIDTH), False
    yield "output.weight", take("thinker.lm_head.weight", 5000, WIDTH), True
    yield "token_embd.weight", take("thinker.model.embed_tokens.weight", 152064, WIDTH), True
    if take.header:
        raise ValueError(f"unused tensors in the checkpoint: {sorted(take.header)[:5]}")


def table(name, entries):
    """A sorted map from 64-bit keys to 32-bit values. The runner searches it where it is, so nothing is built at a start."""
    import numpy as np
    keys = sorted(entries)
    yield f"{name}.keys", np.array(keys, "<i8")
    yield f"{name}.values", np.array([entries[k] for k in keys], "<i4")


def pair(a, b):
    return a << 32 | b


def text_key(text):
    """FNV-1a of the UTF-8 bytes, as a signed number."""
    value = 0xCBF29CE484222325
    for byte in text.encode():
        value = (value ^ byte) * 0x100000001B3 & 0xFFFFFFFFFFFFFFFF
    return value - (1 << 64) if value >> 63 else value


def keyed(entries):
    keys = {text_key(k): v for k, v in entries.items()}
    if len(keys) != len(entries):
        raise ValueError("two words have the same key")
    return keys


def tokenizer_tables(checkpoint):
    """The byte-level BPE vocabulary: the token of every byte, and of every pair that merges. A lower token merges first."""
    import numpy as np
    vocab = json.loads((checkpoint / "vocab.json").read_text(encoding="utf-8"))
    symbols, extra = {}, 256
    for byte in range(256):
        plain = 33 <= byte <= 126 or 161 <= byte <= 172 or byte >= 174
        symbols[byte] = chr(byte if plain else extra)
        extra += not plain
    yield "tokenizer.bytes", np.array([vocab[symbols[b]] for b in range(256)], "<i4")
    merges = [line.split(" ") for line in (checkpoint / "merges.txt").read_text(encoding="utf-8").splitlines()
              if line and not line.startswith("#version")]
    tokens = [vocab[a + b] for a, b in merges]
    if tokens != sorted(tokens) or len(set(tokens)) != len(tokens):
        raise ValueError("merges.txt: the merged tokens are not in order")
    yield from table("tokenizer.merges", {pair(vocab[a], vocab[b]): token for (a, b), token in zip(merges, tokens)})


def unicode_tables():
    """What the splitters need of unicodedata and str: letters, numbers and white space, normal forms, lower case."""
    points = [cp for cp in range(sys.maxunicode + 1) if not 0xD800 <= cp <= 0xDFFF]
    hangul = range(0xAC00, 0xD7A4)  # computed, not looked up

    def runs(value):
        """Where a value begins to hold."""
        starts, last = {}, None
        for cp in points:
            now = value(cp)
            if now != last:
                starts[cp] = last = now
        return starts

    yield from table("unicode.classes", runs(lambda cp: {"L": 1, "N": 2}.get(unicodedata.category(chr(cp))[0], 3 if chr(cp).isspace() else 0)))
    yield from table("unicode.combining", runs(lambda cp: unicodedata.combining(chr(cp))))
    # Full decompositions, as key (code point, index) and value. The compatible ones have the index's bit 8 set.
    decompose = {}
    for form, bit in (("NFD", 0), ("NFKD", 256)):
        for cp in points:
            parts = unicodedata.normalize(form, chr(cp))
            if cp not in hangul and parts != chr(cp) and (not bit or parts != unicodedata.normalize("NFD", chr(cp))):
                decompose.update({pair(cp, bit | i): ord(part) for i, part in enumerate(parts)})
    yield from table("unicode.decompose", decompose)
    compose = {}
    for cp in points:
        parts = unicodedata.decomposition(chr(cp))
        if parts and parts[0] != "<" and " " in parts and unicodedata.normalize("NFC", chr(cp)) == chr(cp):
            a, b = (int(x, 16) for x in parts.split())
            compose[pair(a, b)] = cp
    yield from table("unicode.compose", compose)
    yield from table("unicode.lower", {cp: ord(chr(cp).lower()) for cp in points if chr(cp).lower() != chr(cp) and len(chr(cp).lower()) == 1})


class Plain(pickle.Unpickler):
    def find_class(self, module, name):
        raise ValueError(f"unexpected {module}.{name} in the dictionary")


def japanese_tables(folder):
    """nagisa's word segmentation network: three vocabularies with their vectors, a bidirectional LSTM and a tag model."""
    import numpy as np
    with gzip.open(folder / "nagisa_v001.dict") as stream:
        characters, pairs, words, *_ = Plain(stream).load()
    for name, entries in (("characters", characters), ("pairs", pairs), ("words", words)):
        yield from table(f"japanese.{name}", keyed(entries))
    parameters = {}
    with (folder / "nagisa_v001.model").open(encoding="ascii") as lines:
        for head in lines:
            _, name, shape, *_ = head.split()
            shape = [int(n) for n in shape.strip("{}").split(",")]
            parameters[name] = np.array(next(lines).split(), "<f4").reshape(shape[::-1])  # a row for every column
    for name, key in (("characters", "/_0"), ("pairs", "/_1"), ("words", "/_2"), ("kinds", "/_3"), ("tags", "/_7")):
        yield f"japanese.{name}.vectors", parameters[key]
    for direction, key in (("forward", ""), ("backward", "_1")):
        for part, index in (("input", 0), ("state", 1), ("bias", 2)):
            yield f"japanese.{direction}.{part}", parameters[f"/birnn/vanilla-lstm-builder{key}/_{index}"]
    yield "japanese.out.weight", parameters["/_5"]
    yield "japanese.out.bias", parameters["/_6"]


def korean_table(path):
    words = {line.split()[0] for line in path.read_text(encoding="utf-8").splitlines() if line.strip()}
    yield from table("korean.words", keyed({word: len(word) for word in words if len(word) > 1}))


def frontend_tensors():
    """The periodic Hann window and the Slaney mel filters of WhisperFeatureExtractor with 128 bins."""
    import numpy as np
    yield "a.window", (0.5 - 0.5 * np.cos(2 * np.pi * np.arange(400) / 400)).astype("<f4")

    def mel(hertz):
        return np.where(hertz >= 1000, 15 + np.log(np.maximum(hertz, 1e-9) / 1000) * 27 / np.log(6.4), 3 * hertz / 200)

    def hertz(mels):
        return np.where(mels >= 15, 1000 * np.exp(np.log(6.4) / 27 * (mels - 15)), 200 * mels / 3)

    corners = hertz(np.linspace(mel(np.float64(0)), mel(np.float64(8000)), 130))
    bins = np.linspace(0, 8000, 201)
    rise = (bins[None] - corners[:-2, None]) / np.diff(corners)[:-1, None]
    fall = (corners[2:, None] - bins[None]) / np.diff(corners)[1:, None]
    filters = np.maximum(0, np.minimum(rise, fall)) * (2 / (corners[2:] - corners[:-2]))[:, None]
    yield "a.filters", filters.astype("<f4")


def encode(values, dtype):
    """F32 values as the bytes ggml reads for dtype."""
    import numpy as np
    if dtype == "F16":
        return values.astype("<f2").tobytes()
    if dtype == "BF16":  # exact: the checkpoint is BF16
        return (values.view("<u4") >> 16).astype("<u2").tobytes()
    if dtype != "Q8_0":
        return values.tobytes()
    # Per 32 values an F16 scale, then int8, as ggml's quantize_row_q8_0_ref.
    blocks = values.reshape(-1, 32)
    scale = np.abs(blocks).max(axis=1) / np.float32(127)
    inverse = np.divide(np.float32(1), scale, out=np.zeros_like(scale), where=scale != 0)
    out = np.empty(len(blocks), dtype=[("d", "<f2"), ("q", "i1", 32)])
    out["d"] = scale
    scaled = blocks * inverse[:, None]
    out["q"] = np.sign(scaled) * np.floor(np.abs(scaled) + np.float32(0.5))  # halves away from zero, as roundf
    return out.tobytes()


def text(key, value):
    return (key, 8, string(value))


def convert(checkpoint, korean, nagisa, output, precision):
    config = json.loads((checkpoint / "config.json").read_text(encoding="utf-8"))["thinker_config"]
    expect("config.json audio_config", config["audio_config"], AUDIO)
    expect("config.json text_config", config["text_config"], TEXT)
    added = json.loads((checkpoint / "tokenizer_config.json").read_text(encoding="utf-8"))["added_tokens_decoder"]
    expect("tokenizer_config.json", {token["content"]: int(index) for index, token in added.items()}, TOKENS)
    source = check(checkpoint / "model.safetensors")
    for path in (korean, nagisa / "nagisa_v001.dict", nagisa / "nagisa_v001.model"):
        check(path)

    def tensors():
        kinds = {"<f4": "F32", "<i4": "I32", "<i8": "I64"}
        for part in (frontend_tensors(), tokenizer_tables(checkpoint), unicode_tables(), korean_table(korean), japanese_tables(nagisa)):
            for name, values in part:
                yield name, values, kinds[values.dtype.str]
        for name, values, matrix in model_tensors(Checkpoint(checkpoint / "model.safetensors")):
            kind = "F16" if values.ndim == 4 and precision == "q8_0" else "BF16" if precision == "f32" else precision.upper()
            yield name, values, kind if matrix else "F32"

    scratch, chosen, offset = output.with_suffix(".scratch"), [], 0
    try:
        with scratch.open("wb") as out:
            for name, values, dtype in tensors():
                data = encode(values, dtype)
                out.write(data)
                chosen.append((name, {"dtype": dtype, "shape": list(values.shape), "data_offsets": [offset, offset + len(data)]},
                               scratch, 0))
                offset += len(data)
        write_gguf(output, chosen, [
            ("general.alignment", 4, struct.pack("<I", ALIGN)),
            text("general.architecture", "qwen3-forced-aligner"),
            text("general.name", "Qwen3-ForcedAligner-0.6B"),
            text("general.license", "apache-2.0"),
            text("general.source.url", f"https://huggingface.co/Qwen/Qwen3-ForcedAligner-0.6B/tree/{REVISION}"),
            text("qwen3-forced-aligner.precision", precision),
            text("qwen3-forced-aligner.source_sha256", source),
            text("qwen3-forced-aligner.converter_version", CONVERTER_VERSION),
            text("qwen3-forced-aligner.unicode_version", unicodedata.unidata_version),
        ], GGML_TYPES)
    finally:
        scratch.unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("korean", type=Path)
    parser.add_argument("nagisa", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--precision", choices=PRECISIONS, default="f16")
    args = parser.parse_args()
    try:
        convert(args.checkpoint, args.korean, args.nagisa, args.output, args.precision)
    except (OSError, ValueError, KeyError) as error:
        parser.exit(1, f"{type(error).__name__}: {error}\n")


if __name__ == "__main__":
    main()
