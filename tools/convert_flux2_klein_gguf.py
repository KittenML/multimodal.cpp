#!/usr/bin/env python3
"""Convert black-forest-labs/FLUX.2-klein-4B into the GGUF files of FLUX.2-Klein-4B-GGUF.

    python3 tools/convert_flux2_klein_gguf.py SNAPSHOT_DIR OUT_DIR path/to/vc-gguf-quantize

The transformer comes from the publisher's single-file flux-2-klein-4b.safetensors with names unchanged; the BF16 GGUF,
the text encoder and the VAE copy tensor bytes unchanged. F32 and F16 need numpy (tools/gguf_retype.py); Q8_0 and Q4_K
quantise the block matrices with ggml's quantiser and keep the small input, time, modulation and output projections BF16.
"""
import subprocess
import sys
from pathlib import Path

TOOLS = Path(__file__).resolve().parent
NAME = "flux-2-klein-4b"
KEEP = ("modulation", "time_in", "img_in", "txt_in", "final_layer")


def run(*command):
    subprocess.run([str(part) for part in command], check=True)


def main(snapshot, out, quantize):
    snapshot, out = Path(snapshot), Path(out)
    out.mkdir(parents=True, exist_ok=True)
    copy = (sys.executable, TOOLS / "safetensors_to_gguf.py")
    bf16 = out / f"{NAME}-bf16.gguf"
    run(*copy, bf16, snapshot / f"{NAME}.safetensors")
    run(*copy, out / f"{NAME}-text-encoder-bf16.gguf", snapshot / "text_encoder/model.safetensors.index.json",
        "--tokenizer", snapshot / "tokenizer/tokenizer.json")
    run(*copy, out / "flux2-vae.gguf", snapshot / "vae/diffusion_pytorch_model.safetensors")
    for precision in ("f32", "f16"):
        run(sys.executable, TOOLS / "gguf_retype.py", bf16, out / f"{NAME}-{precision}.gguf", "--type", precision)
    for precision in ("q8_0", "q4_k"):
        run(quantize, bf16, out / f"{NAME}-{precision}.gguf", precision, *(part for name in KEEP for part in ("--keep", name)))


if __name__ == "__main__":
    if len(sys.argv) != 4:
        sys.exit(__doc__)
    main(*sys.argv[1:])
