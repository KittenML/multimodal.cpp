#!/usr/bin/env python3
"""Convert ideogram-ai/Ideogram-4.6-dev into the GGUF files the Ideogram engine reads (no dependencies).

    python3 tools/convert_ideogram46_gguf.py SNAPSHOT_DIR OUT_DIR [path/to/vc-gguf-quantize] [--fp8 FP8_SNAPSHOT_DIR]

Transformer matrices, the text encoder's language model and the VAE keep the publisher's bytes. The transformer's vectors
become F32, an exact widening (ggml multiplies element-wise in FP32). --fp8 adds the publisher's
ideogram-ai/Ideogram-4.6-dev-fp8 transformer: E4M3 codes unchanged, row scales rounded to BF16 as the publisher applies
them, its fused qkv matrices split into q, k and v. With the quantizer, Q8_0 and Q4_K quantize the layers' matrices (the
projections in and out, the time and conditioning matrices and the indicator rows stay as they are) and the text encoder
(its embedding stays BF16). The Ideogram Non-Commercial Model Agreement covers the outputs' redistribution: OUT_DIR gets
the agreement, its Notice file and the statement that the files were modified (docs/licences.md), and the
text encoder's own notice.
"""
import argparse
import json
import shutil
import struct
import subprocess
import sys
from pathlib import Path

TOOLS = Path(__file__).resolve().parent
sys.path.insert(0, str(TOOLS))
from safetensors_to_gguf import ALIGN, string, tensors, write_gguf  # noqa: E402

NAME = "ideogram-4.6-dev"
NOTICE = ("Ideogram 4.6 is provided under and subject to the Ideogram Non-Commercial Model Agreement available at "
          "https://github.com/ideogram-oss/ideogram4.6/blob/main/model_licenses/LICENSE-IDEOGRAM-4-6-NON-COMMERCIAL. "
          "All rights reserved. Copyright \u00a9 Ideogram, Inc.\n\n"
          "The GGUF files here are modified from ideogram-ai/Ideogram-4.6-dev: multimodal.cpp's "
          "tools/convert_ideogram46_gguf.py converted them, and the q8_0, q4_k files are quantized.\n")
TEXT_NOTICE = ("The text encoder files here are the Qwen3-VL-8B-Instruct language model that ideogram-ai/Ideogram-4.6-dev "
               "ships, converted to GGUF (q8_0 and q4_k are quantized). Qwen3-VL is Copyright Alibaba Cloud, under the "
               "Apache License 2.0: https://www.apache.org/licenses/LICENSE-2.0\n")
KEEP = ("adaln_proj", "embed", "indicator", "final_layer", "input_proj", "llm_cond", "ref_latent_proj")


def bf16_to_f32(data):
    out = bytearray(2 * len(data))
    out[2::4], out[3::4] = data[0::2], data[1::2]
    return bytes(out)


def round_to_bf16(data):
    """F32 values rounded to the nearest BF16 (ties to even), still F32."""
    out = bytearray(len(data))
    for i, (bits,) in enumerate(struct.iter_unpack("<I", data)):
        struct.pack_into("<I", out, 4 * i, (bits + 0x7FFF + ((bits >> 16) & 1)) & 0xFFFF0000)
    return bytes(out)


def read(entry):
    _, spec, shard, base = entry
    begin, end = spec["data_offsets"]
    with shard.open("rb") as f:
        f.seek(base + begin)
        return f.read(end - begin)


def transformer(snapshot, converted):
    """The transformer's tensors for write_gguf; the converted ones are written to the file `converted` first."""
    chosen, blobs, offset = [], [], 0

    def add(name, dtype, shape, data):
        nonlocal offset
        chosen.append((name, {"dtype": dtype, "shape": shape, "data_offsets": [offset, offset + len(data)]}, converted, 0))
        blobs.append(data)
        offset += len(data)

    for entry in tensors(snapshot / "transformer/diffusion_pytorch_model.safetensors.index.json"):
        name, spec, shard, base = entry
        shape, dtype = spec["shape"], spec["dtype"]
        if name.endswith(".weight_scale"):
            data = round_to_bf16(read(entry))
            if ".attention.qkv." in name:
                third = len(data) // 3
                for i, part in enumerate(("to_q", "to_k", "to_v")):
                    add(name.replace("qkv", part), "F32", [shape[0] // 3], data[i * third:(i + 1) * third])
            else:
                add(name.replace(".attention.o.", ".attention.to_out.0."), "F32", shape, data)
        elif len(shape) == 1 or "indicator" in name:
            if dtype != "BF16":
                raise SystemExit(f"{name}: expected BF16, got {dtype}")
            add(name, "F32", shape, bf16_to_f32(read(entry)))
        elif ".attention.qkv." in name:  # rows of q, then k, then v
            begin, end = spec["data_offsets"]
            third = (end - begin) // 3
            for i, part in enumerate(("to_q", "to_k", "to_v")):
                rows = {"dtype": dtype, "shape": [shape[0] // 3, shape[1]],
                        "data_offsets": [begin + i * third, begin + (i + 1) * third]}
                chosen.append((name.replace("qkv", part), rows, shard, base))
        else:
            chosen.append((name.replace(".attention.o.", ".attention.to_out.0."), spec, shard, base))
    converted.write_bytes(b"".join(blobs))
    return chosen


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("snapshot", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("quantize", type=Path, nargs="?")
    parser.add_argument("--fp8", type=Path)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(args.snapshot / "model_licenses/LICENSE-IDEOGRAM-4-6-NON-COMMERCIAL", args.out / "LICENSE.md")
    (args.out / "Notice").write_text(NOTICE, encoding="utf-8")
    (args.out / "NOTICE-text-encoder.txt").write_text(TEXT_NOTICE, encoding="utf-8")
    align = ("general.alignment", 4, struct.pack("<I", ALIGN))
    meta = [align, ("general.architecture", 8, string("ideogram4"))]
    converted = args.out / "converted.tmp"
    bf16 = args.out / f"{NAME}-bf16.gguf"
    write_gguf(bf16, transformer(args.snapshot, converted), meta)
    if args.fp8:
        write_gguf(args.out / f"{NAME}-fp8.gguf", transformer(args.fp8, converted), meta)
    converted.unlink()

    text = args.out / f"{NAME}-text-encoder-bf16.gguf"
    tokenizer = (args.snapshot / "tokenizer/tokenizer.json").read_text(encoding="utf-8")
    write_gguf(text, [t for t in tensors(args.snapshot / "text_encoder/model.safetensors")
                      if t[0].startswith("language_model.")],
               [align, ("tokenizer.huggingface.json", 8, string(tokenizer))])
    write_gguf(args.out / f"{NAME}-vae-bf16.gguf",
               list(tensors(args.snapshot / "vae/diffusion_pytorch_model.safetensors")), [align])

    if args.quantize:
        for precision in ("q8_0", "q4_k"):
            for source, out, keep in ((bf16, f"{NAME}-{precision}.gguf", KEEP),
                                      (text, f"{NAME}-text-encoder-{precision}.gguf", ("embed_tokens",))):
                subprocess.run([str(args.quantize), str(source), str(args.out / out), precision,
                                *(part for name in keep for part in ("--keep", name))], check=True)


if __name__ == "__main__":
    main()
