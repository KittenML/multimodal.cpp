#!/usr/bin/env python3
"""Convert black-forest-labs/FLUX.2-klein-4B into the GGUF files of FLUX.2-Klein-4B-GGUF.

    python3 tools/convert_flux2_klein_gguf.py SNAPSHOT_DIR OUT_DIR path/to/vc-gguf-quantize

The transformer comes from the publisher's single-file flux-2-klein-4b.safetensors with names unchanged; the BF16 GGUF,
the text encoder and the VAE copy tensor bytes unchanged. F32 and F16 need numpy (tools/gguf_retype.py); Q8_0 and Q4_K
quantise the block matrices with ggml's quantiser and keep the small input, time, modulation and output projections BF16.
The other GGUF types (Q6_K down to Q2_K) quantise every matrix.
The publisher's FP8 and NVFP4 files, if copied into the snapshot, are converted without requantising.
"""
import json
import subprocess
import sys
from pathlib import Path

TOOLS = Path(__file__).resolve().parent
NAME = "flux-2-klein-4b"
KEEP = ("modulation", "time_in", "img_in", "txt_in", "final_layer")


def run(*command):
    subprocess.run([str(part) for part in command], check=True)


def repack_nvfp4(source, out):
    """Rewrites the publisher's NVFP4 matrices in ggml's block layout, codes and scales unchanged (needs numpy).

    Publisher (the layout NVIDIA's FP4 matmul reads): weight bytes hold value 2i in the high half and 2i + 1 in the low
    one; one E4M3 scale per 16 values, stored in tiles of 128 rows x 4 blocks in the order below. ggml: 64 values in 36
    bytes, the 4 scales first; byte j of sub-block s holds its values j (low half) and j + 8.
    """
    import numpy as np
    sys.path.insert(0, str(TOOLS))
    from safetensors_to_gguf import tensors

    specs = {name: (spec, shard, base) for name, spec, shard, base in tensors(source)}

    def read(name):
        spec, shard, base = specs[name]
        begin, end = spec["data_offsets"]
        return np.fromfile(shard, np.uint8, end - begin, offset=base + begin), spec

    header, blocks, offset = {}, [], 0
    for name, (spec, *_) in specs.items():
        matrix = name.removesuffix("_scale")  # the block scales move into their matrix
        if name.endswith(".weight_scale") and specs.get(matrix, ({},))[0].get("dtype") == "U8":
            continue
        data, _ = read(name)
        dtype, shape = spec["dtype"], spec["shape"]
        if dtype == "U8":
            rows, columns = shape[0], 2 * shape[1]
            packed = data.reshape(rows, columns // 64, 4, 8)
            values = np.stack((packed >> 4, packed & 15), -1).reshape(rows, columns // 64, 4, 16)
            codes = (values[..., :8] | values[..., 8:] << 4).reshape(rows, columns // 64, 32)
            if rows % 128 or columns % 64:
                raise SystemExit(f"{name}: {rows} x {columns} does not fill whole NVFP4 scale tiles")
            row, block = np.arange(rows)[:, None], np.arange(columns // 16)[None, :]
            tile = row // 128 * (columns // 64) + block // 4
            position = tile * 512 + row % 32 * 16 + row % 128 // 32 * 4 + block % 4
            scales = read(name + "_scale")[0][position].reshape(rows, columns // 64, 4)
            data = np.concatenate((scales, codes), -1).reshape(-1)
            dtype, shape = "NVFP4", [rows, columns]
        header[name] = {"dtype": dtype, "shape": shape, "data_offsets": [offset, offset + data.size]}
        blocks.append(data)
        offset += data.size
    encoded = json.dumps(header).encode()
    with open(out, "wb") as f:
        f.write(len(encoded).to_bytes(8, "little") + encoded)
        for data in blocks:
            f.write(data)


def main(snapshot, out, quantize):
    snapshot, out = Path(snapshot), Path(out)
    out.mkdir(parents=True, exist_ok=True)
    copy = (sys.executable, TOOLS / "safetensors_to_gguf.py")
    bf16 = out / f"{NAME}-bf16.gguf"
    run(*copy, bf16, snapshot / f"{NAME}.safetensors")
    run(*copy, out / f"{NAME}-text-encoder-bf16.gguf", snapshot / "text_encoder/model.safetensors.index.json",
        "--tokenizer", snapshot / "tokenizer/tokenizer.json")
    run(*copy, out / "flux2-vae.gguf", snapshot / "vae/diffusion_pytorch_model.safetensors")
    fp8 = snapshot / f"{NAME}-fp8.safetensors"  # black-forest-labs/FLUX.2-klein-4b-fp8, copied into the snapshot
    if fp8.exists():
        run(*copy, out / f"{NAME}-fp8.gguf", fp8)
    nvfp4 = snapshot / f"{NAME}-nvfp4.safetensors"  # black-forest-labs/FLUX.2-klein-4b-nvfp4, likewise
    if nvfp4.exists():
        repacked = out / f"{NAME}-nvfp4.repacked.safetensors"
        repack_nvfp4(nvfp4, repacked)
        run(*copy, out / f"{NAME}-nvfp4.gguf", repacked)
        repacked.unlink()
    for precision in ("f32", "f16"):
        run(sys.executable, TOOLS / "gguf_retype.py", bf16, out / f"{NAME}-{precision}.gguf", "--type", precision)
    for precision in ("q8_0", "q4_k"):
        run(quantize, bf16, out / f"{NAME}-{precision}.gguf", precision, *(part for name in KEEP for part in ("--keep", name)))
    # The other GGUF types diffusers and stable-diffusion.cpp load: every matrix quantised, as they were measured.
    for precision in ("q6_k", "q5_k", "q5_1", "q5_0", "q4_1", "q4_0", "q3_k", "q2_k"):
        run(quantize, bf16, out / f"{NAME}-{precision}.gguf", precision)


if __name__ == "__main__":
    if len(sys.argv) != 4:
        sys.exit(__doc__)
    main(*sys.argv[1:])
