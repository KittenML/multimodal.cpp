#!/usr/bin/env python3
"""Convert a Parakeet TDT 0.6B checkpoint in the Transformers layout (model.safetensors) to the F32 GGUF the
`gguf-asr` runner reads.

  convert_parakeet_gguf.py CHECKPOINT_DIR TEMPLATE.gguf OUT.gguf

TEMPLATE.gguf is the F32 GGUF of parakeet-tdt-0.6b-v3 (Parakeet-TDT-0.6B-v3-GGUF/parakeet-tdt-0.6b-v3-f32.gguf).
A checkpoint of the same architecture and tokenizer, such as moondream/parakeet-ultra, takes its metadata, tokenizer,
tensor table, window and mel filterbank from the template and every weight from the checkpoint. The checkpoint's
voice-activity head (vad_head.*) is not written: the runtime does not read it.
Other precisions come from OUT.gguf: f16, q8_0 and q4_k with `speech quantize OUT.gguf OUT-q8_0.gguf --type q8_0`
(speech.cpp), bf16 with `gguf_retype.py OUT.gguf OUT-bf16.gguf --type bf16 --like OUT-f16.gguf`.
Needs numpy and safetensors.
"""
import argparse
import struct
from pathlib import Path

import numpy as np
from safetensors import safe_open

from gguf_retype import F32, Gguf

BATCH_NORM_EPS = 1e-5  # torch.nn.BatchNorm1d's default, which both NeMo and Transformers use
LINEAR = {  # template tensor (per encoder layer) -> checkpoint tensor
    "ff1_norm": "norm_feed_forward1", "ff1_up": "feed_forward1.linear1", "ff1_down": "feed_forward1.linear2",
    "ff2_norm": "norm_feed_forward2", "ff2_up": "feed_forward2.linear1", "ff2_down": "feed_forward2.linear2",
    "attn_norm": "norm_self_att", "attn_q": "self_attn.q_proj", "attn_k": "self_attn.k_proj",
    "attn_v": "self_attn.v_proj", "attn_out": "self_attn.o_proj", "attn_pos": "self_attn.relative_k_proj",
    "conv_norm": "norm_conv", "out_norm": "norm_out",
}


def weights(checkpoint):
    """{template tensor name: float32 array} of every weight, and the checkpoint names that were read."""
    read, out = set(), {}
    with safe_open(checkpoint, framework="np") as f:
        names = set(f.keys())

        def get(name):
            read.add(name)
            return f.get_tensor(name).astype(np.float32)

        def copy(target, source):
            for part in ("weight", "bias"):
                if f"{source}.{part}" in names:
                    out[f"{target}.{part}"] = get(f"{source}.{part}")

        sub = "encoder.subsampling.layers."
        copy("sub.conv.0", sub + "0")
        for i, (depthwise, pointwise) in enumerate(((2, 3), (5, 6)), start=1):
            copy(f"sub.conv.{i}.dw", sub + str(depthwise))
            copy(f"sub.conv.{i}.pw", sub + str(pointwise))
            out[f"sub.conv.{i}.pw.weight"] = out[f"sub.conv.{i}.pw.weight"][:, :, 0, 0]
        copy("sub.out", "encoder.subsampling.linear")

        layer = 0
        while f"encoder.layers.{layer}.norm_out.weight" in names:
            a, o = f"encoder.layers.{layer}.", f"blk.{layer}."
            for target, source in LINEAR.items():
                copy(o + target, a + source)
            out[o + "attn_pos_bias_u"] = get(a + "self_attn.bias_u")
            out[o + "attn_pos_bias_v"] = get(a + "self_attn.bias_v")
            # GLU keeps the first half of the pointwise convolution's channels and gates them with the second.
            first = get(a + "conv.pointwise_conv1.weight")[:, :, 0]
            out[o + "conv_pw1_a.weight"], out[o + "conv_pw1_gate.weight"] = np.split(first, 2)
            out[o + "conv_pw2.weight"] = get(a + "conv.pointwise_conv2.weight")[:, :, 0]
            # The batch norm after the depthwise convolution is folded into it, as it applies in evaluation.
            norm = a + "conv.norm."
            scale = get(norm + "weight") / np.sqrt(get(norm + "running_var") + np.float32(BATCH_NORM_EPS))
            out[o + "conv_dw.weight"] = get(a + "conv.depthwise_conv.weight")[:, 0, :] * scale[:, None]
            out[o + "conv_dw.bias"] = (0 - get(norm + "running_mean")) * scale + get(norm + "bias")
            layer += 1

        out["pred.embed.weight"] = get("decoder.embedding.weight")
        for i in range(2):
            lstm = "decoder.lstm."
            out[f"pred.lstm.{i}.ih.weight"] = get(f"{lstm}weight_ih_l{i}")
            out[f"pred.lstm.{i}.hh.weight"] = get(f"{lstm}weight_hh_l{i}")
            out[f"pred.lstm.{i}.bias"] = get(f"{lstm}bias_ih_l{i}") + get(f"{lstm}bias_hh_l{i}")
        copy("joint.enc", "encoder_projector")
        copy("joint.pred", "decoder.decoder_projector")
        copy("joint.out", "joint.head")

        unused = {n for n in names - read if not n.startswith("vad_head.") and not n.endswith("num_batches_tracked")}
        if unused:
            raise SystemExit(f"checkpoint tensors this converter does not know: {sorted(unused)[:8]}")
    return out


def string(text):
    data = text.encode()
    return struct.pack("<Q", len(data)) + data


def metadata(template, values):
    """The template's key/value block with the given string keys replaced (None drops the key), and its key count."""
    block, count = bytearray(), 0
    template.pos = template.kv_start
    while template.pos < template.kv_end:
        start = template.pos
        key = template.string()
        template.skip(template.take("I"))
        if key not in values:
            block += template.buf[start:template.pos].tobytes()
        elif values[key] is None:
            continue
        else:
            block += string(key) + struct.pack("<I", 8) + string(values[key])  # 8: GGUF string
        count += 1
    return block, count


def convert(checkpoint, template_path, output, repository, revision):
    template = Gguf(template_path)
    found = weights(checkpoint / "model.safetensors")
    for name, dims, kind, _ in template.tensors:
        if name.startswith("frontend."):
            continue
        if name not in found:
            raise SystemExit(f"checkpoint lacks {name}")
        if kind != F32 or list(found[name].shape) != dims[::-1]:
            raise SystemExit(f"{name}: checkpoint shape {list(found[name].shape)}, template {dims[::-1]} (F32)")
    missing = set(found) - {name for name, *_ in template.tensors}
    if missing:
        raise SystemExit(f"template lacks {sorted(missing)[:8]}")
    owner, model = repository.split("/")
    url = f"https://huggingface.co/{repository}"
    block, count = metadata(template, {
        "general.name": model, "general.organization": owner, "general.basename": model, "general.version": None,
        "general.source.url": f"{url}/tree/{revision}", "general.source.repo_url": url})
    # The tensor table is the template's: the same names, shapes, types and offsets.
    template.pos = template.kv_end
    for _ in template.tensors:
        template.string()
        dimensions = template.take("I")
        template.pos += 8 * dimensions + 12
    table = template.buf[template.kv_end:template.pos].tobytes()
    pad = lambda n: -n % template.alignment
    with open(output, "wb") as out:
        out.write(b"GGUF" + struct.pack("<IQQ", 3, len(template.tensors), count) + block + table)
        out.write(b"\0" * pad(out.tell()))
        for name, dims, kind, offset in template.tensors:
            data = template.raw(dims, kind, offset) if name.startswith("frontend.") else found[name]
            data = np.ascontiguousarray(data).tobytes()
            out.write(data + b"\0" * pad(len(data)))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("template", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--repo", default="moondream/parakeet-ultra", help="the checkpoint's Hugging Face repository")
    parser.add_argument("--revision", default="73175eb7aeb0d82f1e2a6b53b3aabc10a90bcd0b")
    args = parser.parse_args()
    convert(args.checkpoint, args.template, args.output, args.repo, args.revision)


if __name__ == "__main__":
    main()
