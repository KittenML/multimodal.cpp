#!/usr/bin/env python3
"""Convert pyannote's speaker-diarization-community-1 pipeline to one GGUF (needs torch, numpy, safetensors).

  convert_pyannote_gguf.py [FOLDER [OUT.gguf]] [--type f32|f16|bf16]

FOLDER is the publisher's repository at the pinned revision, with segmentation/, embedding/ and plda/. Without it the
files are downloaded (needs huggingface_hub): the repository is gated, so accept its terms on Hugging Face and log in
first. Without OUT.gguf the pack goes to build/pyannote-community-1/TYPE, the folder that multimodal asks for. --type sets how the embedding network's convolution and head weights are stored;
the segmentation network stays F32 and the PLDA matrices F64.

The embedding network is WeSpeaker's ResNet34-LM, under the tensor names convert_wespeaker_gguf.py writes. Two things
are computed here so that the runtime does not have to: the SincNet filters from their two frequencies each, and the
order of the PLDA's axes.
"""
import argparse
import hashlib
import struct
import tempfile
from pathlib import Path

from convert_wespeaker_gguf import expected, sha256
from safetensors_to_gguf import ALIGN, TYPES, string, tensors, write_gguf

CONVERTER_VERSION = "1"
PUBLISHER = "pyannote/speaker-diarization-community-1"
REVISION = "3533c8cf8e369892e6b79ff1bf80f7b0286a54ee"
SHA256 = {
    "segmentation/pytorch_model.bin": "7ad24338d844fb95985486eb1a464e32d229f6d7a03c9abe60f978bacf3f816e",
    "embedding/pytorch_model.bin": "6f10ff60898a1d185fa22e1d11e0bfa8a92efec811f11bca48cb8cafebefd929",
    "plda/plda.npz": "9b77bcd840692710dd3496f62ecfeed8d8e5f002fd991b785079b244eab7d255",
    "plda/xvec_transform.npz": "325f1ce8e48f7e55e9c8aa47e05d2766b7c48c4b25b8de8dd751e7a4cc5fbe8f",
}


def sinc_filters(low_hz, band_hz, window, n):
    """asteroid-filterbanks' ParamSincFB.filters(): 40 even and 40 odd band-pass filters of 251 taps."""
    import torch

    low = 50 + torch.abs(low_hz)
    high = torch.clamp(low + 50 + torch.abs(band_hz), 50, 8000.0)
    band = (high - low)[:, 0]
    ft_low, ft_high = torch.matmul(low, n), torch.matmul(high, n)
    both = []
    for odd in (False, True):
        if odd:
            left = ((torch.cos(ft_low) - torch.cos(ft_high)) / (n / 2)) * window
            center = torch.zeros_like(band.view(-1, 1))
            right = -torch.flip(left, dims=[1])
        else:
            left = ((torch.sin(ft_high) - torch.sin(ft_low)) / (n / 2)) * window
            center = 2 * band.view(-1, 1)
            right = torch.flip(left, dims=[1])
        both.append(torch.cat([left, center, right], dim=1) / (2 * band[:, None]))
    return torch.cat(both, dim=0)


def segmentation(state):
    """The runtime's names for the segmentation network's tensors."""
    bank = "sincnet.conv1d.0.filterbank."
    rows = {"filters": sinc_filters(state[bank + "low_hz_"], state[bank + "band_hz_"], state[bank + "window_"],
                                    state[bank + "n_"])}
    for leaf in ("weight", "bias"):
        rows[f"wav_norm.{leaf}"] = state[f"sincnet.wav_norm1d.{leaf}"]
        for i in range(3):
            rows[f"norm{i}.{leaf}"] = state[f"sincnet.norm1d.{i}.{leaf}"]
        for i in (1, 2):
            rows[f"conv{i}.{leaf}"] = state[f"sincnet.conv1d.{i}.{leaf}"]
        for name in ("linear.0", "linear.1", "classifier"):
            rows[f"{name}.{leaf}"] = state[f"{name}.{leaf}"]
    for layer in range(4):
        for way, suffix in (("fwd", ""), ("bwd", "_reverse")):
            for ours, theirs in (("w_ih", "weight_ih"), ("w_hh", "weight_hh"), ("b_ih", "bias_ih"), ("b_hh", "bias_hh")):
                rows[f"lstm.{layer}.{way}.{ours}"] = state[f"lstm.{theirs}_l{layer}{suffix}"]
    return {"segmentation." + k: v for k, v in rows.items()}


def plda(folder):
    """The x-vector transform, and the PLDA with its axes ordered as utils/vbx.py orders them: that takes the
    eigenvectors of between-speaker against within-speaker covariance, largest first. With tr and psi as stored, those
    are the rows of tr themselves and the values psi (W = inv(tr' tr), B = inv(tr' / psi tr), so B tr' = W tr' psi), up to
    signs, which cancel in VBx."""
    import numpy as np
    import torch

    x, p = np.load(folder / "plda/xvec_transform.npz"), np.load(folder / "plda/plda.npz")
    order = np.argsort(-p["psi"], kind="stable")
    rows = {"mean1": x["mean1"], "mean2": x["mean2"], "lda": x["lda"], "mean": p["mu"], "axes": p["tr"][order],
            "phi": p["psi"][order]}
    return {"plda." + k: torch.from_numpy(np.ascontiguousarray(v, dtype=np.float64)) for k, v in rows.items()}


def convert(folder, output, kind="f32"):
    import torch
    from safetensors.torch import save_file

    for name, want in SHA256.items():
        if sha256(folder / name) != want:
            raise ValueError(f"{folder / name}: SHA-256 mismatch for {PUBLISHER} {REVISION}")

    def load(name):  # a Lightning checkpoint: its hyperparameters need the full unpickler, and the hash is checked
        return torch.load(folder / name, map_location="cpu", weights_only=False)["state_dict"]

    embedding = {k.removeprefix("resnet."): v for k, v in load("embedding/pytorch_model.bin").items()}
    dtype = {"f32": torch.float32, "f16": torch.float16, "bf16": torch.bfloat16}[kind]
    rows = {}
    for name, shape in expected().items():
        got = embedding.get(name)
        if got is None or got.dtype != torch.float32 or list(got.shape) != shape:
            raise ValueError(f"{name}: expected a float32 tensor of shape {shape}")
        rows[name] = got.to(dtype) if got.dim() > 1 else got
    rows.update(segmentation(load("segmentation/pytorch_model.bin")))
    rows.update(plda(folder))

    def text(key, value):
        return (key, 8, string(value))

    def number(key, value):
        return (key, 4, struct.pack("<I", value))  # 4: uint32

    metadata = [
        ("general.alignment", 4, struct.pack("<I", ALIGN)),
        text("general.architecture", "pyannote_diarization"),
        text("general.name", "pyannote speaker-diarization community-1"),
        text("general.license", "cc-by-4.0"),
        text("general.source.url", f"https://huggingface.co/{PUBLISHER}/tree/{REVISION}"),
        text("pyannote.converter_version", CONVERTER_VERSION),
        text("pyannote.source_sha256", " ".join(f"{k}={v}" for k, v in SHA256.items())),
        number("pyannote.sample_rate", 16000),
    ]
    with tempfile.TemporaryDirectory() as tmp:
        staged = Path(tmp) / "model.safetensors"
        save_file({name: value.contiguous().clone() for name, value in rows.items()}, staged)
        # ggml type 28 is F64, for the PLDA matrices
        write_gguf(output, sorted(tensors(staged), key=lambda t: t[0]), metadata, types={**TYPES, "F64": 28})
    with output.open("rb") as stream:
        print(f"SHA-256 {hashlib.file_digest(stream, 'sha256').hexdigest()}  {output}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("folder", type=Path, nargs="?")
    parser.add_argument("output", type=Path, nargs="?")
    parser.add_argument("--type", choices=("f32", "f16", "bf16"), default="f32")
    args = parser.parse_args()
    try:
        folder, output = args.folder, args.output
        if folder is None:
            from huggingface_hub import snapshot_download

            folder = Path(snapshot_download(PUBLISHER, revision=REVISION, allow_patterns=list(SHA256)))
        printed = None
        if output is None:
            printed = Path("build/pyannote-community-1", args.type).resolve()
            output = printed / "Pyannote-Community-1-GGUF" / f"pyannote-community-1-{args.type}.gguf"
            output.parent.mkdir(parents=True, exist_ok=True)
        convert(folder, output, args.type)
        if printed:
            print(printed)
    except (OSError, ValueError) as error:
        parser.exit(1, f"{error}\n")


if __name__ == "__main__":
    main()
