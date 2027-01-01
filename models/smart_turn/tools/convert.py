"""Convert Pipecat's official Smart Turn v3.2 F32 ONNX export to GGUF."""
import argparse
import hashlib
from pathlib import Path

from gguf import GGUFWriter
import numpy as np
import onnx
from onnx import numpy_helper

REVISION = "f766f81d3cfdf7737ac64aad813d91bbfd56bf93"
SOURCE_SHA256 = "ab8dc64b88713f90b571c15b714bd1330e6c883cad8763dacf65c9376dc539be"
PROJECTIONS = (
    (17, 25, 32, 75, 79, 88),
    (92, 100, 107, 148, 152, 161),
    (165, 173, 180, 221, 225, 234),
    (238, 246, 253, 294, 298, 307),
)

def convert(source, output):
    if hashlib.sha256(source.read_bytes()).hexdigest() != SOURCE_SHA256:
        raise ValueError("expected the pinned smart-turn-v3.2-gpu.onnx F32 export")
    model = onnx.load(source, load_external_data=False)
    data = {tensor.name: numpy_helper.to_array(tensor) for tensor in model.graph.initializer}
    writer = GGUFWriter(output, "smart_turn")
    writer.add_name("Smart Turn v3.2")
    writer.add_license("BSD-2-Clause")
    writer.add_string("smart_turn.source_revision", REVISION)
    writer.add_string("smart_turn.source_sha256", SOURCE_SHA256)
    writer.add_uint32("general.file_type", 0)

    def add(target, source, shape, transpose=False):
        tensor = data[source]
        if transpose:
            tensor = tensor.T
        if tensor.dtype != np.float32 or tensor.shape != shape or not np.isfinite(tensor).all():
            raise ValueError(f"unexpected tensor {source}: {tensor.dtype} {tensor.shape}")
        writer.add_tensor(target, np.ascontiguousarray(tensor))

    def pair(target, prefix, shape, projection=None, bias=True):
        key = f"val_{projection}" if projection is not None else prefix + ".weight"
        add(target + ".weight", key, shape, transpose=projection is not None)
        if bias:
            add(target + ".bias", prefix + ".bias", (shape[0],))

    pair("conv1", "inner.encoder.conv1", (384, 80, 3))
    pair("conv2", "inner.encoder.conv2", (384, 384, 3))
    add("position.weight", "inner.encoder.embed_positions.weight", (400, 384))
    for index, ids in enumerate(PROJECTIONS):
        target = f"blk.{index}."
        prefix = f"inner.encoder.layers.{index}."
        pair(target + "attn_norm", prefix + "self_attn_layer_norm", (384,))
        pair(target + "ffn_norm", prefix + "final_layer_norm", (384,))
        for name, suffix, shape, projection in zip(
            ("attn_q", "attn_k", "attn_v", "attn_out", "ffn_up", "ffn_down"),
            ("self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.out_proj", "fc1", "fc2"),
            ((384, 384), (384, 384), (384, 384), (384, 384), (1536, 384), (384, 1536)),
            ids, strict=True,
        ):
            pair(target + name, prefix + suffix, shape, projection, bias=name != "attn_k")

    pair("encoder_norm", "inner.encoder.layer_norm", (384,))
    pair("pool_up", "inner.pool_attention.0", (256, 384), 311)
    pair("pool_score", "inner.pool_attention.2", (1, 256), 313)
    pair("head_up", "inner.classifier.0", (256, 384))
    pair("head_norm", "inner.classifier.1", (256,))
    pair("head_mid", "inner.classifier.4", (64, 256))
    pair("head_out", "inner.classifier.6", (1, 64))
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("onnx", type=Path)
    parser.add_argument("gguf", type=Path)
    args = parser.parse_args()
    convert(args.onnx, args.gguf)
