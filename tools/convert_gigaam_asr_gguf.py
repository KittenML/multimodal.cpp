#!/usr/bin/env python3
"""Convert a pinned Salute GigaAM speech recognition checkpoint to GGUF (needs numpy).

  convert_gigaam_asr_gguf.py ASSETS DETECTOR OUT.gguf [--precision f32|f16|bf16|q8_0]
ASSETS is one revision of https://huggingface.co/ai-sage/GigaAM-v3 (e2e_rnnt, e2e_ctc, rnnt or ctc): config.json,
pytorch_model.bin and, for the e2e models, tokenizer.model; or of https://huggingface.co/ai-sage/GigaAM-v4 (rnnt or ctc)
or https://huggingface.co/ai-sage/GigaAM-Multilingual-v2 (rnnt): config.json, model.safetensors and, for rnnt,
e2e_tokenizer.model and raw_tokenizer.model. DETECTOR is vad.safetensors of GigaAM-v4, the speech detector that cuts long
recordings for every GigaAM model.

The publisher stores the encoder in F16 and the head in F32. An f32 pack keeps every matrix that F16 holds exactly in F16, under
its name with .f16 added, which tells the runner to widen it to F32; the other precisions store the encoder's matrices in that
type. The head, the detector, norms, biases and depthwise kernels are always F32 in the pack; on a GPU the runner converts the heads
of the other precisions to their type.
"""
import argparse
import collections
import hashlib
import json
import pickle
import struct
import zipfile
from pathlib import Path

from safetensors_to_gguf import ALIGN, TYPES, string, write_gguf

CONVERTER_VERSION = "1"
PRECISIONS = ("f32", "f16", "bf16", "q8_0")
GGML_TYPES = {**TYPES, "Q8_0": 8}
PUBLISHER = "https://huggingface.co/ai-sage/"
WIDTH = 768
DETECTOR = "fd8dfeba717992416d7f76689977c4ae9e9cc99737c1853ed625355b9f2bf692"  # SHA-256 of vad.safetensors
# branch: revision, SHA-256 of pytorch_model.bin
REVISIONS = {
    "e2e_rnnt": ("7655ad717f8122257385bb4b2f373db3697e8680", "afc6dcbae8320ea56f2cddebc0f13fbf62c9d59b6ddcad899782623c8610826a"),
    "e2e_ctc": ("cec030b4c4f35d928e4a9044a3bdb29ebd499fac", "9801f83ef3979779982c4f83ec1c234d7571e8c1a5aa2bfc0b09ceb97a16cd75"),
    "rnnt": ("c7f128b8accdd9624df905e5c2d7b7a48c27c0d8", "a89b662052ad2b8129b334ab45c171b04fc6699d69bd6917575013ff79172ec2"),
    "ctc": ("15ef3b5a88da78f93134b3cb7f015c70aefa8946", "64d9c925df4bfd57e19f7b26d001106f9c5a35bd088a71c5bde071bf92c4a559"),
}
# SHA-256 of model.safetensors: name, repository, revision
ZAPFORMERS = {
    "2c38690c38edbd9dfc2190f1a2dacdcfbea2a692078457fc145a6034c031840a": ("v4 rnnt", "GigaAM-v4", "9fe3ebf50c9e0cce5eed60d546938632238b6a96"),
    "f82cd5d3ef5158ac0318a21c207129da04040a191ca1c49078192826e3c01eed": ("v4 ctc", "GigaAM-v4", "5b81216afa29c8b5a1a3e64c424c8416e18c1e5b"),
    "1ea6b24faa308791b02e6916450a63b2a2ff401a7d890e08deaf34fc2acfe869": ("Multilingual v2 rnnt", "GigaAM-Multilingual-v2", "c21483b5e185ff32f6fb2e2c801f92f4e7fbfee8"),
}
# The runner's sizes are compiled in, so any other value is a different model.
ENCODER = dict(feat_in=64, n_layers=16, d_model=WIDTH, subsampling="conv1d", subs_kernel_size=5, subsampling_factor=4,
               ff_expansion_factor=4, self_attention_model="rotary", pos_emb_max_len=5000, n_heads=16,
               conv_kernel_size=5, conv_norm_type="layer_norm")
FRONTEND = dict(sample_rate=16000, features=64, win_length=320, hop_length=160, mel_scale="htk", n_fft=320,
                mel_norm=None, center=False)


def expect(source, values, wanted):
    for key, value in wanted.items():
        if values.get(key) != value:
            raise ValueError(f"{source}: {key} is {values.get(key)!r}, this runner supports {value!r}")


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def load_tensors(path):
    """The dense tensors of a PyTorch zip checkpoint as F32 arrays, without PyTorch. Only tensor records are allowed."""
    import numpy as np
    kinds = {"HalfStorage": "<f2", "FloatStorage": "<f4"}
    with zipfile.ZipFile(path) as archive:
        index = next(name for name in archive.namelist() if name.endswith("/data.pkl"))
        root = index.removesuffix("data.pkl")

        def rebuild(storage, offset, shape, stride, *_):
            dense, step = [], 1
            for size in reversed(shape):
                dense.insert(0, step)
                step *= size
            if any(a != b for a, b, size in zip(stride, dense, shape) if size > 1):
                raise ValueError("a tensor is not contiguous")
            return storage[offset:offset + step].reshape(shape).astype("<f4")

        class Reader(pickle.Unpickler):
            def find_class(self, module, name):
                if (module, name) == ("collections", "OrderedDict"):
                    return collections.OrderedDict
                if (module, name) == ("torch._utils", "_rebuild_tensor_v2"):
                    return rebuild
                if module == "torch" and name in kinds:
                    return kinds[name]
                raise ValueError(f"unexpected {module}.{name} in the checkpoint")

            def persistent_load(self, key):
                _, kind, name, _, _ = key
                return np.frombuffer(archive.read(f"{root}data/{name}"), kind)

        with archive.open(index) as stream:
            return {name.removeprefix("model."): value for name, value in Reader(stream).load().items()}


def sentencepiece_pieces(path):
    """The pieces of a SentencePiece model. Its file is a protobuf whose field 1 repeats {1: piece, 2: score, 3: type}."""
    data = path.read_bytes()

    def fields(blob):
        at = 0

        def varint():
            nonlocal at
            value = shift = 0
            while True:
                byte = blob[at]
                at += 1
                value |= (byte & 127) << shift
                shift += 7
                if byte < 128:
                    return value

        while at < len(blob):
            tag = varint()
            if tag & 7 == 0:
                yield tag >> 3, varint()
            else:
                size = varint() if tag & 7 == 2 else {1: 8, 5: 4}[tag & 7]
                yield tag >> 3, blob[at:at + size]
                at += size

    pieces = []
    for field, value in fields(data):
        if field == 1:
            piece = dict(fields(value))
            kind = piece.get(3, 1)
            if kind not in (1, 2, 4) or (kind == 2) != (len(pieces) == 0):  # normal, unknown (id 0), user defined
                raise ValueError(f"{path.name}: unsupported piece type {kind}")
            pieces.append(piece[1].decode("utf-8"))
    return pieces


def encode(values, dtype):
    """F32 values as the bytes ggml reads for dtype."""
    import numpy as np
    if dtype == "F32":
        return values.tobytes()
    if dtype == "F16":
        return values.astype("<f2").tobytes()
    if dtype == "BF16":  # round to nearest even, as ggml does
        bits = values.view("<u4")
        return ((bits + 0x7FFF + ((bits >> 16) & 1)) >> 16).astype("<u2").tobytes()
    # Q8_0: per 32 values an F16 scale, then int8, as ggml's quantize_row_q8_0_ref.
    blocks = values.reshape(-1, 32)
    scale = np.abs(blocks).max(axis=1) / np.float32(127)
    inverse = np.divide(np.float32(1), scale, out=np.zeros_like(scale), where=scale != 0)
    out = np.empty(len(blocks), dtype=[("d", "<f2"), ("q", "i1", 32)])
    out["d"] = scale
    scaled = (blocks * inverse[:, None]).astype(np.float64)
    out["q"] = np.sign(scaled) * np.floor(np.abs(scaled) + 0.5)  # halves away from zero, as roundf
    return out.tobytes()


def exact_in_half(values):
    import numpy as np
    with np.errstate(over="ignore"):
        return bool(np.array_equal(values.astype("<f2").astype("<f4"), values))


def load_safetensors(path):
    """The tensors of a safetensors file as F32 arrays."""
    import numpy as np
    data = path.read_bytes()
    size, = struct.unpack_from("<Q", data)
    tensors = {}
    for name, spec in json.loads(data[8:8 + size]).items():
        if name == "__metadata__":
            continue
        kind = {"F32": "<f4", "F16": "<f2"}.get(spec["dtype"])
        if kind is None:
            raise ValueError(f"{path.name}: {name} is {spec['dtype']}, expected F32 or F16")
        begin, end = spec["data_offsets"]
        values = np.frombuffer(data[8 + size + begin:8 + size + end], kind).reshape(spec["shape"]).astype("<f4")
        tensors[name.removeprefix("model.")] = values
    return tensors


class Taken:
    """Hands out the tensors of a checkpoint after checking their shape, and remembers which were used."""

    def __init__(self, source):
        self.source, self.used = source, set()

    def __call__(self, name, *shape):
        self.used.add(name)
        if self.source[name].shape != shape:
            raise ValueError(f"{name}: shape {self.source[name].shape}, expected {shape}")
        return self.source[name]

    def finish(self):
        if self.used != set(self.source):
            raise ValueError(f"unused tensors in the checkpoint: {sorted(set(self.source) - self.used)[:5]}")


def frontend_tensors(take):
    yield "frontend.window", take("preprocessor.featurizer.0.spectrogram.window", 320), False
    yield "frontend.filters", take("preprocessor.featurizer.0.mel_scale.fb", 161, 64).T, False


def encoder_tensors(take, layers, width, expansion, stride_kernel, kernel):
    """(name, F32 array, whether the pack's precision applies) for every tensor of a Conformer encoder.

    Shapes are the runner's: a strided convolution becomes one matrix over its stacked input frames, and the query and
    key projections, which read the same input, become one matrix.
    """
    import numpy as np
    for i, (index, channels) in enumerate(((0, 64), (2, width))):
        name = f"encoder.pre_encode.conv.{index}"
        weight = take(f"{name}.weight", width, channels, stride_kernel)
        yield f"subsample.{i}.weight", weight.transpose(0, 2, 1).reshape(width, -1), True
        yield f"subsample.{i}.bias", take(f"{name}.bias", width), False
    for i in range(layers):
        a, b = f"encoder.layers.{i}.", f"layers.{i}."

        def norm(old, new):
            yield f"{b}{new}.weight", take(f"{a}{old}.weight", width), False
            yield f"{b}{new}.bias", take(f"{a}{old}.bias", width), False

        def linear(old, new, rows, columns, *one):
            yield f"{b}{new}.weight", take(f"{a}{old}.weight", rows, columns, *one).reshape(rows, columns), True
            yield f"{b}{new}.bias", take(f"{a}{old}.bias", rows), False

        for j in (1, 2):
            yield from norm(f"norm_feed_forward{j}", f"ffn{j}.norm")
            yield from linear(f"feed_forward{j}.linear1", f"ffn{j}.up", expansion * width, width)
            yield from linear(f"feed_forward{j}.linear2", f"ffn{j}.down", width, expansion * width)
        yield from norm("norm_self_att", "attn.norm")
        for part, square in (("weight", (width, width)), ("bias", (width,))):
            q, k = (take(f"{a}self_attn.linear_{x}.{part}", *square) for x in "qk")
            yield f"{b}attn.qk.{part}", np.concatenate((q, k)), part == "weight"
        yield from linear("self_attn.linear_v", "attn.v", width, width)
        yield from linear("self_attn.linear_out", "attn.out", width, width)
        yield from norm("norm_conv", "conv.norm")
        yield from linear("conv.pointwise_conv1", "conv.gate", 2 * width, width, 1)
        yield f"{b}conv.depth.weight", take(f"{a}conv.depthwise_conv.weight", width, 1, kernel)[:, 0].T, False
        yield f"{b}conv.depth.bias", take(f"{a}conv.depthwise_conv.bias", width), False
        yield from norm("conv.batch_norm", "conv.depth_norm")
        yield from linear("conv.pointwise_conv2", "conv.out", width, width, 1)
        yield from norm("norm_out", "norm")


def pack_tensors(source, detector):
    """(name, F32 array, whether the pack's precision applies) for every tensor the runner reads."""
    take = Taken(source)
    yield from frontend_tensors(take)
    yield from encoder_tensors(take, 16, WIDTH, 4, 5, 5)
    yield from head_tensors(take, "head.", "", WIDTH)
    take.finish()
    yield from detector_tensors(detector)


def head_tensors(take, old, new, width):
    """A transducer's predictor and joint network, or a CTC layer."""
    if f"{old}joint.enc.weight" in take.source:
        classes = take.source[f"{old}joint.joint_net.1.bias"].shape[0]
        lstm = f"{old}decoder.lstm."
        yield f"{new}predictor.embedding", take(f"{old}decoder.embed.weight", classes, 320), False
        yield f"{new}predictor.input.weight", take(f"{lstm}weight_ih_l0", 1280, 320), False
        yield f"{new}predictor.hidden.weight", take(f"{lstm}weight_hh_l0", 1280, 320), False
        yield f"{new}predictor.bias", take(f"{lstm}bias_ih_l0", 1280) + take(f"{lstm}bias_hh_l0", 1280), False
        for a, b, rows, columns in (("pred", "predictor", 320, 320), ("enc", "encoder", 320, width),
                                    ("joint_net.1", "out", classes, 320)):
            yield f"{new}joint.{b}.weight", take(f"{old}joint.{a}.weight", rows, columns), False
            yield f"{new}joint.{b}.bias", take(f"{old}joint.{a}.bias", rows), False
    else:
        classes = take.source[f"{old}decoder_layers.0.bias"].shape[0]
        yield f"{new}ctc.weight", take(f"{old}decoder_layers.0.weight", classes, width, 1).reshape(classes, width), False
        yield f"{new}ctc.bias", take(f"{old}decoder_layers.0.bias", classes), False


def zapformer_tensors(source, detector, shape):
    """(name, F32 array, whether the pack's precision applies) for every tensor of GigaAM v4 and Multilingual v2."""
    take = Taken(source)
    yield from frontend_tensors(take)
    c1, c2, c3 = shape["channels"]
    width = shape["width"][0]

    def linear(old, new, rows, columns, matrix=True):
        yield f"{new}.weight", take(f"{old}.weight", rows, columns), matrix
        yield f"{new}.bias", take(f"{old}.bias", rows), False

    def convolution(old, new, *dims):
        yield f"{new}.weight", take(f"encoder.encoder_embed.{old}.weight", *dims), False
        yield f"{new}.bias", take(f"encoder.encoder_embed.{old}.bias", dims[0]), False

    yield from convolution("conv1", "embed.conv1", c1, 1, 3, 3)
    yield from convolution("conv2", "embed.conv2", c2, c1, 3, 3)
    yield from convolution("conv3", "embed.conv3", c3, c2, 3, 3)
    yield from convolution("convnext.depthwise_conv", "embed.depth", c3, 1, 3, 3)
    for old, new, rows, columns in (("pointwise_conv1", "up", 3 * c3, c3), ("pointwise_conv2", "down", c3, 3 * c3)):
        name = f"encoder.encoder_embed.convnext.{old}"
        yield f"embed.{new}.weight", take(f"{name}.weight", rows, columns, 1, 1).reshape(rows, columns), False
        yield f"embed.{new}.bias", take(f"{name}.bias", rows), False
    yield from linear("encoder.encoder_embed.out", "embed.out", width, 15 * c3)
    film, index = shape["film"], 0
    for i in range(len(shape["width"])):
        a, b = f"encoder.encoder.encoders.{i}.", f"stacks.{i}."
        inner, heads, head = shape["width"][i], shape["heads"][i], shape["head"][i]
        outer, hidden, kernel = width * shape["factor"][i], inner * shape["expansion"][i], shape["kernel"][i]
        # The way in and the way out share an orthogonal matrix, whose scale the publisher applies in forward().
        proj = take(f"{a}proj.weight", inner, outer) * (outer ** -0.5 / 0.3)
        yield f"{b}in.weight", proj, True
        yield f"{b}out.weight", proj.T, True
        yield f"{b}scale", take(f"{a}input_scale", 1), False
        yield f"{b}mix", take(f"{a}residual_scales", shape["layers"][i] + 1), False
        for j in range(shape["layers"][i]):
            c, d = f"{a}layers.{j}.", f"{b}layers.{j}."
            for f in (1, 2) if kernel else (1,):
                yield from linear(f"{c}feed_forward{f}.in_proj", f"{d}ffn{f}.up", hidden, inner)
                yield from linear(f"{c}feed_forward{f}.out_proj", f"{d}ffn{f}.down", inner, hidden)
            yield f"{d}attn.norm", take(f"{c}self_attn.in_norm.weight", inner), False
            # The rotary embedding turns neighbouring values of a head together, the runner value i with value i + head / 2.
            order = [h * head + 2 * pair + side for h in range(2 * heads) for side in (0, 1) for pair in range(head // 2)]
            yield f"{d}attn.qk.weight", take(f"{c}self_attn.qk_in_proj.weight", 2 * heads * head, inner)[order], True
            yield f"{d}attn.qk.bias", take(f"{c}self_attn.qk_in_proj.bias", 2 * heads * head)[order], False
            yield from linear(f"{c}self_attn.vg_in_proj", f"{d}attn.vg", 3 * heads * head, inner)
            yield from linear(f"{c}self_attn.out_proj", f"{d}attn.out", inner, heads * head)
            if kernel:
                yield from linear(f"{c}conv_module.in_proj", f"{d}conv.gate", 2 * inner, inner)
                depth = take(f"{c}conv_module.depthwise_conv.weight", inner, 1, kernel)
                yield f"{d}conv.depth.weight", depth[:, 0].T, False
                yield f"{d}conv.depth.bias", take(f"{c}conv_module.depthwise_conv.bias", inner), False
                yield f"{d}conv.mean", take(f"{c}conv_module.weighted_mean.weights", inner), False
                yield from linear(f"{c}conv_module.out_proj", f"{d}conv.out", inner, inner)
            yield f"{d}norm", take(f"{c}norm.weight", inner), False
            index += 1
            if film and index % film == 0:
                yield from linear(f"encoder.language_film.projections.{index - 1}", f"{d}film", 2 * inner, 128, False)
    yield "norm.scale", take("encoder.encoder.out_norm.scale").reshape(1), False
    yield "norm.eps", take("encoder.encoder.out_norm.eps").reshape(1), False
    if film:
        yield "language.embedding", take("language_embedding.weight", 32, 128), False
        yield from linear("language_fusion.kernel.0", "language.up", 2048, width + 128, False)
        yield from linear("language_fusion.kernel.3", "language.down", width, 2048, False)
    for head in ("e2e", "raw"):
        yield from head_tensors(take, f"heads.{head}.", f"{head}.", width)
    take.used.update(name for name in source if ".rope_bank." in name)  # cosines and sines, which the runner computes
    take.finish()
    yield from detector_tensors(detector)


def detector_tensors(source):
    take = Taken(source)
    for name, values, _ in frontend_tensors(take):  # the recogniser's are rounded to 8 bits, these are not
        yield f"vad.{name}", values, False
    for name, values, _ in encoder_tensors(take, 5, 128, 2, 3, 15):
        yield f"vad.{name}", values, False
    yield "vad.head.weight", take("head.decoder_layers.0.weight", 1, 128, 1).reshape(1, 128), False
    yield "vad.head.bias", take("head.decoder_layers.0.bias", 1), False
    take.finish()


def conformer(assets, config, detector):
    """The tensors and metadata of a GigaAM v3 pack."""
    variant = config["model_name"].removeprefix("v3_")
    if variant not in REVISIONS:
        raise ValueError(f"config.json: unsupported model {config['model_name']}")
    expect("config.json encoder", config["encoder"], ENCODER)
    expect("config.json preprocessor", config["preprocessor"], FRONTEND)
    revision, wanted = REVISIONS[variant]
    if sha256(assets / "pytorch_model.bin") != wanted:
        raise ValueError(f"pytorch_model.bin: SHA-256 mismatch for {revision}")
    e2e = variant.startswith("e2e")
    pieces = sentencepiece_pieces(assets / "tokenizer.model") if e2e else config["decoding"]["vocabulary"]
    return pack_tensors(load_tensors(assets / "pytorch_model.bin"), detector), [
        text("general.name", f"GigaAM v3 {variant}"),
        text("general.source.url", f"{PUBLISHER}GigaAM-v3/tree/{revision}"),
        text("gigaam.source_sha256", wanted),
        text("gigaam.encoder", "conformer"),
        text("gigaam.head", "rnnt" if "rnnt" in variant else "ctc"),
        text("gigaam.tokenizer", "sentencepiece" if e2e else "characters"),
        strings("gigaam.tokens", pieces),
    ]


def zapformer(assets, config, detector):
    """The tensors and metadata of a GigaAM v4 or Multilingual v2 pack."""
    checkpoint = sha256(assets / "model.safetensors")
    if checkpoint not in ZAPFORMERS:
        raise ValueError("model.safetensors: not one of the pinned checkpoints")
    name, repository, revision = ZAPFORMERS[checkpoint]
    encoder, language = config["encoder"], config.get("language_conditioning")
    expect("config.json encoder", encoder, dict(in_channels=64, causal_frontend=True, dual_mode=True, chunk_size=[-1, 4, 8, 16],
                                                window_size=[[-1, -1], [32, 0], [32, 0], [32, 0]]))
    expect("config.json preprocessor", config["preprocessor"], FRONTEND)

    def numbers(key):
        return [int(n) for n in encoder[key].split(",")]

    shape = {"channels": numbers("frontend_channels"), "factor": numbers("downsampling_factor"), "width": numbers("encoder_dim"),
             "layers": numbers("num_encoder_layers"), "heads": numbers("num_heads"), "head": numbers("query_head_dim"),
             "expansion": numbers("feedforward_multiple"), "kernel": numbers("conv_params"),
             "film": language["film"]["every_n"] if language else 0}
    expect("config.json encoder", encoder, {"value_head_dim": encoder["query_head_dim"]})
    ctc = "ctc" in name
    vocabulary = {head: config["decodings"][head]["vocabulary"] if ctc else sentencepiece_pieces(assets / f"{head}_tokenizer.model")
                  for head in ("e2e", "raw")}
    return zapformer_tensors(load_safetensors(assets / "model.safetensors"), detector, shape), [
        text("general.name", f"GigaAM {name}"),
        text("general.source.url", f"{PUBLISHER}{repository}/tree/{revision}"),
        text("gigaam.source_sha256", checkpoint),
        text("gigaam.encoder", "zapformer"),
        text("gigaam.activation", encoder.get("activation", "swish").lower()),
        *((f"gigaam.stack.{key}", 9, struct.pack(f"<IQ{len(shape[key])}i", 5, len(shape[key]), *shape[key]))
          for key in ("channels", "factor", "width", "layers", "heads", "head", "expansion", "kernel")),
        number("gigaam.film", shape["film"]),
        text("gigaam.head", "ctc" if ctc else "rnnt"),
        number("gigaam.max_symbols", 1 if ctc else config["decodings"]["e2e"]["max_symbols_per_step"]),
        text("gigaam.tokenizer", "characters" if ctc else "sentencepiece"),
        *(strings(f"gigaam.tokens.{head}", pieces) for head, pieces in vocabulary.items()),
        *([strings("gigaam.languages", language["languages"])] if language else []),
    ]


def text(key, value):
    return (key, 8, string(value))


def number(key, value):
    return (key, 5, struct.pack("<i", value))


def strings(key, values):
    return (key, 9, struct.pack("<IQ", 8, len(values)) + b"".join(string(v) for v in values))


def convert(assets, detector, output, precision="f32"):
    config = json.loads((assets / "config.json").read_text(encoding="utf-8"))["cfg"]
    if sha256(detector) != DETECTOR:
        raise ValueError(f"{detector.name}: SHA-256 mismatch")
    speech = load_safetensors(detector)
    tensors, metadata = conformer(assets, config["model"]["cfg"], speech) if "model" in config else zapformer(assets, config, speech)
    scratch, chosen, offset = output.with_suffix(".scratch"), [], 0
    try:
        with scratch.open("wb") as out:
            for name, values, matrix in tensors:
                dtype = precision.upper() if matrix else "F32"
                if matrix and dtype == "F32" and exact_in_half(values):
                    name, dtype = name + ".f16", "F16"
                data = encode(values.copy(order="C"), dtype)
                out.write(data)
                chosen.append((name, {"dtype": dtype, "shape": list(values.shape), "data_offsets": [offset, offset + len(data)]},
                               scratch, 0))
                offset += len(data)
        write_gguf(output, chosen, [
            ("general.alignment", 4, struct.pack("<I", ALIGN)),
            text("general.architecture", "gigaam"),
            text("general.license", "mit"),
            text("gigaam.converter_version", CONVERTER_VERSION),
            *metadata,
        ], GGML_TYPES)
    finally:
        scratch.unlink(missing_ok=True)
    print(f"SHA-256 {sha256(output)}  {output}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("assets", type=Path)
    parser.add_argument("detector", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--precision", choices=PRECISIONS, default="f32")
    args = parser.parse_args()
    try:
        convert(args.assets, args.detector, args.output, args.precision)
    except (OSError, ValueError, KeyError) as error:
        parser.exit(1, f"{type(error).__name__}: {error}\n")


if __name__ == "__main__":
    main()
