#!/usr/bin/env python3
"""Make the two files that Mithi runs from, out of the publisher's package. Needs uv and an NVIDIA GPU.

  python3 tools/mithi_pack_to_gguf.py OUT_DIR                 # write the files to upload under OUT_DIR
  python3 tools/mithi_pack_to_gguf.py OUT_DIR --pin COMMIT    # after uploading the text file: pin it at that commit

mithi-v1-flash-f32.gguf  every weight: the CPU export's mithi_small.msw as "small/<name>" and its decoder tensors as
                         "decoder/<name>", tensor bytes unchanged.
mithi-v1-flash-text.tar  everything else, inside mithi-v1-flash-text.gguf (tools/sidecars_to_gguf.py): the engine's
                         manifest and decoder graph, the text front end's vocabulary, lexicons, tagger and tables,
                         eSpeak NG's data, and the licences. The same packages give the same bytes.
"""

import argparse
import hashlib
import io
import json
import os
import struct
import sys
import tarfile
import tempfile
from pathlib import Path
from urllib.request import urlopen

ROOT = Path(__file__).resolve().parents[1]
FOLDER = "Mithi-V1-Flash-GGUF"
GGUF, TEXT, TEXT_PACK = (f"{FOLDER}/mithi-v1-flash-{name}" for name in ("f32.gguf", "text.tar", "text.gguf"))
REQUIREMENTS = (
    "torch==2.8.0", "transformers==5.4.0", "safetensors==0.7.0", "soundfile==0.13.1", "sentencepiece==0.2.1",
    "numpy==1.26.4", "misaki[en]==0.9.4", "espeakng-loader==0.2.4", "phonemizer-fork==3.3.2", "num2words==0.5.14",
    "en-core-web-sm @ https://github.com/explosion/spacy-models/releases/download/"
    "en_core_web_sm-3.8.0/en_core_web_sm-3.8.0-py3-none-any.whl",
)
# Licence texts that no package brings along: name in licenses/, address, SHA-256.
LICENSES = (
    ("espeak-ng", "https://raw.githubusercontent.com/espeak-ng/espeak-ng/1.52.0/COPYING",
     "8ceb4b9ee5adedde47b31e975c1d90c73ad27b6b165a1dcd80c7c545eb65b903"),
    ("indic-bert", "https://raw.githubusercontent.com/AI4Bharat/Indic-BERT-v1/93169ad11167c9f756ec78ffdce65eb10ec09a4d/LICENSE",
     "fa5899ecca52fd4e52bb0bd0b169c374ed3c7958ba411c757548f8da2c40682e"),
)
NOTICE = """# Mithi V1 Flash: text data and settings

Made by tools/mithi_pack_to_gguf.py of Multimodal.cpp (https://github.com/KittenML/multimodal.cpp) from
https://huggingface.co/Oomni/mithi-v1-flash at 01716823f690fe90d986d2deeb2d52e589fbf157, Apache-2.0 (LICENSE).

| Files | From | Licence |
|---|---|---|
| manifest.json, mithi_decoder_fp32_arch.json, cuda_fold.f64, fe_assets/vocab.json | Mithi V1 Flash by Oomni, built on Maya2-native by Maya Research | Apache-2.0 |
| fe_assets/kokoro_config.json | Kokoro-82M by hexgrad, https://github.com/hexgrad/kokoro | Apache-2.0 |
| fe_assets/indic_encoder | indic-bert by AI4Bharat, https://huggingface.co/ai4bharat/indic-bert | MIT (licenses/indic-bert.txt) |
| mithi_fe_data/maya_tables_*.json | the Maya Research text normaliser in Mithi's package | Apache-2.0 |
| mithi_fe_data/us_gold.json, us_silver.json | misaki 0.9.4, https://github.com/hexgrad/misaki | Apache-2.0 (licenses/misaki.txt) |
| mithi_fe_data/spacy_en.* | en_core_web_sm 3.8.0 by Explosion, https://github.com/explosion/spacy-models | MIT (licenses/en_core_web_sm.txt and its sources) |
| espeak-ng-data | eSpeak NG 1.52.0 as shipped in espeakng-loader 0.2.4, unmodified; source: https://github.com/espeak-ng/espeak-ng/tree/1.52.0 | GPL-3.0-or-later (licenses/espeak-ng.txt) |

Changes: tables, tagger weights and settings were converted to JSON and raw numbers. The eSpeak NG data is a separate
work, read by a helper program of its own.
"""
# ggml types: F32, BF16
F32, BF16 = 0, 30
ALIGN = 64


def string(text):
    data = text.encode()
    return struct.pack("<Q", len(data)) + data


def w1x1(blob):
    magic, _, count = struct.unpack_from("<4sII", blob)
    if magic != b"W1X1":
        raise SystemExit("mithi_decoder_fp32.bin is not a W1X1 file")
    for i in range(count):
        name, offset, nbytes, _ = struct.unpack_from("<64sQII", blob, 12 + 80 * i)
        _, _, ndim = struct.unpack_from("<BBH", blob, offset)
        shape = struct.unpack_from(f"<{ndim}i", blob, offset + 4)
        yield name.split(b"\0")[0].decode(), shape, F32, blob[offset + 4 + 4 * ndim:offset + nbytes]


def msw1(blob):
    magic, count = struct.unpack_from("<4sI", blob)
    if magic != b"MSW1":
        raise SystemExit("mithi_small.msw is not an MSW1 file")
    at = 8
    for _ in range(count):
        length, = struct.unpack_from("<H", blob, at)
        name = blob[at + 2:at + 2 + length].decode()
        dtype, ndim = struct.unpack_from("<BB", blob, at + 2 + length)
        at += 4 + length
        shape = struct.unpack_from(f"<{ndim}i", blob, at)
        at += 4 * ndim
        size = 2 if dtype == 1 else 4
        for d in shape:
            size *= d
        yield name, shape, BF16 if dtype == 1 else F32, blob[at:at + size]
        at += size


def tensors(pack):
    found = [("small/" + n, *rest) for n, *rest in msw1((pack / "mithi_small.msw").read_bytes())]
    return found + [("decoder/" + n, *rest) for n, *rest in w1x1((pack / "mithi_decoder_fp32.bin").read_bytes())]


def write_gguf(out, tensors):
    head = [b"GGUF" + struct.pack("<IQQ", 3, len(tensors), 2),
            string("general.alignment") + struct.pack("<II", 4, ALIGN),
            string("general.architecture") + struct.pack("<I", 8) + string("mithi")]
    data = []
    offset = 0
    for name, shape, kind, raw in tensors:
        count = 1
        for d in shape:
            count *= d
        if not 1 <= len(shape) <= 4 or len(raw) != count * (2 if kind == BF16 else 4):
            raise SystemExit(f"{name}: unsupported tensor ({len(raw)} bytes, shape {list(shape)})")
        head.append(string(name) + struct.pack(f"<I{len(shape)}QIQ", len(shape), *reversed(shape), kind, offset))
        data += [raw, bytes(-len(raw) % ALIGN)]
        offset += len(raw) + len(data[-1])
    head = b"".join(head)
    with out.open("wb") as stream:
        stream.write(head + bytes(-len(head) % ALIGN))
        stream.writelines(data)


def archive(files):
    """An uncompressed ustar with fixed order, owners and times: the same files give the same bytes."""
    out = io.BytesIO()
    with tarfile.open(fileobj=out, mode="w", format=tarfile.USTAR_FORMAT) as tar:
        for name in sorted(files):
            entry = tarfile.TarInfo(name)
            entry.size, entry.mode = len(files[name]), 0o644
            tar.addfile(entry, io.BytesIO(files[name]))
    return out.getvalue()


def fold_factors(cuda, cpu, v):
    """One float64 a row (output channel) that turns `cpu` into `cuda`: v * g / |v| as a CPU and a GPU round it.

    v is BF16, so models/mithi/gpu_weights.h gets it back exactly from cpu / factor.
    """
    import numpy as np
    rows = cuda.shape[0]
    cuda, cpu, v = cuda.reshape(rows, -1), cpu.reshape(rows, -1), np.abs(v.reshape(rows, -1).astype(np.float64))
    size = np.abs(cuda)
    # The factors that round to this value lie between its neighbours' midpoints; a row's factor is inside them all.
    above, below = ((np.nextafter(size, np.float32(to)).astype(np.float64) + size) / 2 for to in (np.inf, 0))
    with np.errstate(divide="ignore", invalid="ignore"):
        low = np.where(v > 0, below / v, 0).max(1)
        high = np.where(v > 0, above / v, np.inf).min(1)
    factors = (low + high) / 2
    bits = (cpu / factors[:, None]).astype(np.float32).view(np.uint32)
    back = (((bits + 0x7fff + ((bits >> 16) & 1)) >> 16) << 16).view(np.float32)
    if not np.array_equal((back * factors[:, None]).astype(np.float32), cuda):
        raise SystemExit("the CUDA weights cannot be made from the CPU weights with one factor a channel")
    return factors


def cuda_only(vcmp, weights, assets):
    """What only the CUDA pack has: its weight-norm rounding and its settings. Returns (names, factors, tensors, meta)."""
    import numpy as np
    from safetensors import safe_open
    blob = vcmp.read_bytes()
    length, = struct.unpack_from("<Q", blob, 8)
    header = json.loads(blob[16:16 + length])
    start = (16 + length + 63) // 64 * 64

    def tensor(name):
        entry = header["tensors"][name]
        count = int(np.prod(entry["shape"]))
        return np.frombuffer(blob, np.float32, count, start + entry["offset"]).reshape(entry["shape"])

    by_shape = {}
    for name, shape, kind, raw in weights:
        if kind == F32:
            by_shape.setdefault(tuple(shape), []).append((name, np.frombuffer(raw, np.float32).reshape(shape)))
    names, factors = [], []
    suffix = ".parametrizations.weight.original1"
    with safe_open(str(assets / "decoder.safetensors"), "pt") as checkpoint:
        for key in sorted(k for k in checkpoint.keys() if k.endswith(suffix)):
            cuda = tensor(f"kokoro.{key.removesuffix(suffix)}.weight")
            name, cpu = next((n, w) for n, w in by_shape[cuda.shape] if np.allclose(w, cuda, rtol=1e-5, atol=1e-9))
            names.append(name)
            factors.append(fold_factors(cuda, cpu, checkpoint.get_tensor(key).float().numpy()))
    return names, np.concatenate(factors).astype("<f8").tobytes(), tensor, header["meta"]


def build(out, assets):
    """Runs in the environment with REQUIREMENTS: `assets` is the publisher's package."""
    import espeakng_loader
    from importlib.metadata import distribution
    from get_model import run
    from ready_gguf import sha256
    from sidecars_to_gguf import write_pack
    tools = ROOT / "models/mithi"
    with tempfile.TemporaryDirectory(prefix=".mithi-", dir=out) as temporary:
        work = Path(temporary)
        run(sys.executable, tools / "engine/tools/export_mithi_pack.py", "--assets", assets, "--out", work / "cpu")
        run(sys.executable, tools / "cuda/tools/convert_pack.py", "--assets", assets, "--out", work / "mithi.vcmp")
        fixed = {**os.environ, "PYTHONHASHSEED": "0"}  # sets are written in iteration order
        run(sys.executable, tools / "phone/tools/export_fe_data.py", "--out", work / "tables", env=fixed)
        run(sys.executable, tools / "phone/tools/export_maya_tables.py", "--assets", assets, "--out", work / "tables", env=fixed)
        weights = tensors(work / "cpu")
        names, factors, tensor, meta = cuda_only(work / "mithi.vcmp", weights, assets)
        sys.path.insert(0, str(assets))
        from mithi_tts import prosody
        manifest = json.loads((work / "cpu/manifest.json").read_text(encoding="utf-8"))
        del manifest["files"], manifest["asset_manifest_sha256"]
        manifest.update({key: meta[key] for key in ("abs_classes", "rel_classes")},
                        **{key: getattr(prosody, key) for key in ("D_P", "D_E", "N_ST", "N_E", "PITCH_NONE", "REF_P", "REF_E")},
                        stft_window=[float(x) for x in tensor("stft.window")], cuda_fold=names)
        files = {
            "LICENSE": (assets / "LICENSE").read_bytes(),
            "NOTICE.md": NOTICE.encode(),
            "manifest.json": (json.dumps(manifest, indent=1) + "\n").encode(),
            "cuda_fold.f64": factors,
            "mithi_decoder_fp32_arch.json": (work / "cpu/mithi_decoder_fp32_arch.json").read_bytes(),
            "fe_assets/vocab.json": (assets / "mithi_tts/vocab.json").read_bytes(),
        }
        for name in ("kokoro_config.json", "indic_encoder/spiece.model", "indic_encoder/old2new.npy"):
            files[f"fe_assets/{name}"] = (assets / name).read_bytes()
        for path in (work / "tables").iterdir():
            files[f"mithi_fe_data/{path.name}"] = path.read_bytes()
        espeak = Path(espeakng_loader.get_data_path())
        for path in espeak.rglob("*"):
            if path.is_file():
                files[f"espeak-ng-data/{path.relative_to(espeak).as_posix()}"] = path.read_bytes()
        for target, package, source in (("misaki", "misaki", "licenses/LICENSE"), ("en_core_web_sm", "en-core-web-sm", "LICENSE"),
                                        ("en_core_web_sm-sources", "en-core-web-sm", "LICENSES_SOURCES")):
            files[f"licenses/{target}.txt"] = next(Path(distribution(package).locate_file(f)).read_bytes()
                                                   for f in distribution(package).files if f.as_posix().endswith(f".dist-info/{source}"))
        for target, address, digest in LICENSES:
            with urlopen(address, timeout=60) as reply:
                files[f"licenses/{target}.txt"] = reply.read()
            if hashlib.sha256(files[f"licenses/{target}.txt"]).hexdigest() != digest:
                raise SystemExit(f"{address} is not the expected text")
    (out / FOLDER).mkdir(exist_ok=True)
    write_gguf(out / GGUF, weights)
    write_pack(out / TEXT_PACK, {TEXT: archive(files)})
    for name in (GGUF, TEXT_PACK):
        print(f"{sha256(out / name)}  {(out / name).stat().st_size:>10}  {name}")


def pin(out, commit):
    from ready_gguf import embedded_file, sha256
    if len(commit) != 40 or set(commit) - set("0123456789abcdef"):
        raise SystemExit("COMMIT must be the 40-character Hugging Face commit that holds the files")
    path = Path(__file__).with_name("gguf-release.json")
    release = json.loads(path.read_text(encoding="utf-8"))
    if (out / GGUF).exists() and sha256(out / GGUF) != release["sha256"][GGUF]:  # it is published, so it may be missing here
        raise SystemExit(f"{GGUF} is not the published file")
    text = embedded_file(out / TEXT_PACK, TEXT)
    release["sha256"].update({TEXT_PACK: sha256(out / TEXT_PACK), TEXT: hashlib.sha256(text).hexdigest()})
    release["sizes"].update({TEXT_PACK: (out / TEXT_PACK).stat().st_size, TEXT: len(text)})
    release["packed"] = dict(sorted({**release["packed"], TEXT: TEXT_PACK}.items()))
    release["file_revisions"] = dict(sorted({**release["file_revisions"], TEXT_PACK: commit}.items()))
    path.write_text(json.dumps(release, indent=2) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("out", type=Path)
    parser.add_argument("--pin", metavar="COMMIT")
    parser.add_argument("--assets", type=Path, help="the publisher's package, with this Python's own packages")
    args = parser.parse_args()
    args.out = args.out.resolve()
    args.out.mkdir(parents=True, exist_ok=True)
    if args.pin:
        pin(args.out, args.pin)
    elif args.assets:
        build(args.out, args.assets.resolve())
    else:
        from get_model import env_python, fetch_snapshot, run
        python = env_python(args.out / ".setup", "mithi", *REQUIREMENTS, torch_backend="cu128")
        with tempfile.TemporaryDirectory(prefix=".assets-", dir=args.out) as temporary:
            fetch_snapshot(args.out / ".setup", "mithi", Path(temporary) / "assets")
            run(python, Path(__file__).resolve(), args.out, "--assets", Path(temporary) / "assets")


if __name__ == "__main__":
    main()
