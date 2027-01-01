#!/usr/bin/env python3
"""Convert a whisper.cpp ggml .bin (base, small, large-v3 or large-v3-turbo) into the Whisper GGUF pack, and verify it.

The GGUF keeps every tensor exactly (name, shape, type, bytes) and stores the legacy header parts as data:
  KV       whisper.<hparam> (int32) for the 11 hparams, whisper.source_sha256
  tensors  whisper.mel_filters (F32, ne = [n_fft, n_mel]), whisper.vocab (I8, the legacy vocab block:
           int32 n then per token uint32 length + bytes), then every model tensor in source order.
`verify` rebuilds the legacy byte stream from the GGUF, the same way models/whisper/ggml/gguf_loader.cc
feeds whisper.cpp, and checks that it is byte-identical to the source file.

  python whisper_gguf.py convert ggml-large-v3-turbo.bin whisper-large-v3-turbo-f16.gguf [NATIVE_DIR]
(The pinned ggml-large-v3-turbo-q8_0.bin converts the same way, to whisper-large-v3-turbo-q8_0.gguf: Q8_0 blocks are
copied as they are.)
NATIVE_DIR (optional) holds meta.json and vocab.bin from models/whisper/cuda/tools/convert.py: the tokenizer and decoding
metadata the hand-written fast paths read, stored as whisper.native.meta_json (string) and whisper.native.vocab_bin (I8).
  python whisper_gguf.py verify  whisper-large-v3-turbo-f16.gguf ggml-large-v3-turbo.bin
  python whisper_gguf.py verify-f32 whisper-large-v3-turbo-f16.gguf ggml-model-f32.bin
verify-f32 checks the load option weight_type "f32" (FP16 tensors streamed as FP32, ftype 0) against a whisper.cpp
FP32 conversion of the same checkpoint.
  python whisper_gguf.py convert-pt my-turbo.pt whisper-large-v3-turbo-f16.gguf my-turbo.gguf
The OpenAI checkpoint supplies all the weights. The catalog F16 file supplies tokenizer data and mel filters.
Needs `pip install gguf numpy` and, for convert-pt only, PyTorch.
"""
import hashlib
import json
from pathlib import Path
import struct
import sys

import numpy as np

HPARAMS = ("n_vocab", "n_audio_ctx", "n_audio_state", "n_audio_head", "n_audio_layer", "n_text_ctx",
           "n_text_state", "n_text_head", "n_text_layer", "n_mels", "ftype")
MAGIC = 0x67676D6C
NP_TYPES = {0: np.float32, 1: np.float16}
Q8_0 = 8  # ggml block quantisation: 32 values = FP16 scale + 32 int8 (34 bytes); the pinned *-q8_0.bin uses it


def read_legacy(path):
    data = memoryview(Path(path).read_bytes())
    pos = 0

    def take(n):
        nonlocal pos
        chunk = data[pos:pos + n]
        if len(chunk) != n:
            raise ValueError("truncated ggml file")
        pos += n
        return chunk

    if struct.unpack("<I", take(4))[0] != MAGIC:
        raise ValueError("not a legacy ggml Whisper file")
    hparams = dict(zip(HPARAMS, struct.unpack("<11i", take(44))))
    n_mel, n_fft = struct.unpack("<2i", take(8))
    mel = np.frombuffer(take(4 * n_mel * n_fft), dtype="<f4").reshape(n_mel, n_fft)
    vocab_start = pos
    (n_vocab,) = struct.unpack("<i", take(4))
    for _ in range(n_vocab):
        (length,) = struct.unpack("<I", take(4))
        take(length)
    vocab = np.frombuffer(data[vocab_start:pos], dtype=np.int8)
    tensors = []
    while pos < len(data):
        n_dims, length, ttype = struct.unpack("<3i", take(12))
        ne = struct.unpack(f"<{n_dims}i", take(4 * n_dims))
        name = bytes(take(length)).decode()
        count = int(np.prod(ne))
        if ttype == Q8_0:  # kept as raw blocks, rows of ne[0] values
            rows = count // ne[0]
            array = np.frombuffer(take(count // 32 * 34), dtype=np.uint8).reshape(rows, ne[0] // 32 * 34)
            tensors.append((name, array, Q8_0))
            continue
        if ttype not in NP_TYPES:
            raise ValueError(f"unsupported tensor type {ttype} for {name}")
        dtype = np.dtype(NP_TYPES[ttype]).newbyteorder("<")
        array = np.frombuffer(take(count * dtype.itemsize), dtype=dtype).reshape(tuple(reversed(ne)))
        tensors.append((name, array, None))
    return hparams, mel, vocab, tensors


def file_sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def convert(source, output, native=None):
    import gguf

    hparams, mel, vocab, tensors = read_legacy(source)
    writer = gguf.GGUFWriter(output, "whisper")
    sizes = {(6, 6): "base", (12, 12): "small", (32, 32): "large-v3"}
    writer.add_name("whisper-" + sizes.get((hparams["n_audio_layer"], hparams["n_text_layer"]), "large-v3-turbo"))
    for key in HPARAMS:
        writer.add_int32(f"whisper.{key}", hparams[key])
    writer.add_string("whisper.source_sha256", file_sha256(source))
    writer.add_tensor("whisper.mel_filters", np.ascontiguousarray(mel))
    writer.add_tensor("whisper.vocab", np.ascontiguousarray(vocab))
    if native:
        writer.add_string("whisper.native.meta_json", (Path(native) / "meta.json").read_text())
        writer.add_tensor("whisper.native.vocab_bin", np.frombuffer((Path(native) / "vocab.bin").read_bytes(), dtype=np.int8))
    for name, array, quant in tensors:
        if quant == Q8_0:
            writer.add_tensor(name, np.ascontiguousarray(array), raw_dtype=gguf.GGMLQuantizationType.Q8_0)
        else:
            writer.add_tensor(name, np.ascontiguousarray(array))
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()


def convert_pt(source, template, output):
    """Replace all model tensors, keeping Turbo's tokenizer, mel filters and tensor layout."""

    import gguf
    import torch

    if Path(output).exists() or Path(output).is_symlink():
        raise FileExistsError(f"{output} already exists")
    reader = gguf.GGUFReader(template)
    if not all("whisper." + name in reader.fields for name in (*HPARAMS, "native.meta_json")):
        raise ValueError("use the catalog Whisper large-v3-turbo F16 GGUF as the template")
    dims = {key: int(reader.fields[f"whisper.{key}"].parts[-1][0]) for key in HPARAMS}
    if tuple(dims.values()) != (51866, 1500, 1280, 20, 32, 448, 1280, 20, 4, 128, 1):
        raise ValueError("expected a Whisper large-v3-turbo F16 GGUF template")
    checkpoint = torch.load(source, map_location="cpu", weights_only=True)
    if not isinstance(checkpoint, dict) or checkpoint.get("dims") != {k: dims[k] for k in HPARAMS[:-1]}:
        raise ValueError("checkpoint dimensions do not match Whisper large-v3-turbo")
    state = checkpoint.get("model_state_dict")
    assets = {"whisper.vocab", "whisper.mel_filters", "whisper.native.vocab_bin"}
    names = {t.name for t in reader.tensors}
    if not isinstance(state, dict) or not assets <= names or set(state) != names - assets:
        raise ValueError("expected a complete Turbo checkpoint and the catalog F16 GGUF with tokenizer data")

    digest = file_sha256(source)
    meta = json.loads(bytes(reader.fields["whisper.native.meta_json"].parts[-1]))
    meta["checkpoint_sha256"] = digest
    writer = gguf.GGUFWriter(output, "whisper")
    writer.add_name("whisper-large-v3-turbo")
    for key, value in dims.items():
        writer.add_int32(f"whisper.{key}", value)
    writer.add_string("whisper.source_sha256", digest)
    writer.add_string("whisper.native.meta_json", json.dumps(meta, sort_keys=True, indent=1))
    for tensor in reader.tensors:
        name = tensor.name
        data = tensor.data
        if name not in assets:
            weight = state[name]
            if not torch.is_tensor(weight) or not weight.is_floating_point() or int(tensor.tensor_type) not in NP_TYPES:
                raise ValueError(f"incompatible Whisper weight: {name}")
            if name in ("encoder.conv1.bias", "encoder.conv2.bias") and weight.ndim == 1:
                weight = weight[:, None]  # whisper.cpp stores each convolution bias as a column
            if weight.shape != data.shape:
                raise ValueError(f"incompatible Whisper weight: {name}")
            dtype = torch.float16 if data.dtype == np.float16 else torch.float32
            data = weight.detach().to(dtype).contiguous().numpy()
            if not np.isfinite(data).all():
                raise ValueError(f"non-finite values after conversion to {data.dtype}: {name}")
        writer.add_tensor(name, data)
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()


def legacy_chunks(path, widen=False):
    import gguf

    reader = gguf.GGUFReader(path)
    fields = reader.fields
    yield struct.pack("<I", MAGIC)
    hparams = [int(fields[f"whisper.{k}"].parts[-1][0]) for k in HPARAMS]
    if widen:
        hparams[-1] = 0
    yield struct.pack("<11i", *hparams)
    by_name = {t.name: t for t in reader.tensors}
    mel = by_name["whisper.mel_filters"]
    yield struct.pack("<2i", int(mel.shape[1]), int(mel.shape[0]))
    yield np.ascontiguousarray(mel.data)
    yield np.ascontiguousarray(by_name["whisper.vocab"].data)
    for tensor in reader.tensors:
        if tensor.name.startswith("whisper."):
            continue
        ne = [int(x) for x in tensor.shape]
        name = tensor.name.encode()
        data = np.asarray(tensor.data)
        ttype = int(tensor.tensor_type)
        if widen and ttype == 1:
            data, ttype = data.astype("<f4"), 0
        yield struct.pack(f"<3i{len(ne)}i", len(ne), len(name), ttype, *ne) + name
        yield np.ascontiguousarray(data)


def legacy_stream(path, widen=False):
    return b"".join(legacy_chunks(path, widen))


def main(argv):
    if len(argv) in (3, 4) and argv[0] == "convert":
        convert(*argv[1:])
    elif len(argv) == 4 and argv[0] == "convert-pt":
        try:
            convert_pt(*argv[1:])
        except (ValueError, FileNotFoundError, FileExistsError) as error:
            sys.exit(f"could not convert Whisper checkpoint: {error}")
    elif len(argv) == 3 and argv[0] in ("verify", "verify-f32"):
        digest = hashlib.sha256()
        for chunk in legacy_chunks(argv[1], argv[0] == "verify-f32"):
            digest.update(chunk)
        rebuilt = digest.hexdigest()
        source = file_sha256(argv[2])
        print({"rebuilt_sha256": rebuilt, "source_sha256": source, "identical": rebuilt == source})
        return 0 if rebuilt == source else 1
    else:
        print(__doc__)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
