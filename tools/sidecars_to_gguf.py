#!/usr/bin/env python3
"""Put the model repository's non-GGUF sidecar files into GGUF packs, one per model folder.

  python3 tools/sidecars_to_gguf.py OUT_DIR                 # download the pinned files, write the packs
  python3 tools/sidecars_to_gguf.py OUT_DIR --pin COMMIT    # after uploading OUT_DIR: pin the packs at that commit

A pack holds each file's bytes unchanged, under its repository path, in audio.cpp's audiocpp.embedded_files.* metadata.
--pin adds the packs to tools/gguf-release.json and maps every file to its pack ("packed"); the CLI and
tools/ready_gguf.py then copy the file out of the pack and check its pinned SHA-256. Catalogs do not change.
Files already in OUT_DIR/.files (same SHA-256) are not downloaded again.
"""

import argparse
import hashlib
import json
from pathlib import Path
import struct

from ready_gguf import embedded_file, fetch_gguf, release_revision, sha256

_PIN = Path(__file__).with_name("gguf-release.json")

# pack -> (folder, files in it)
_TERNARY = [f"native/text/{name}" for name in ("data_words.txt", "nemo_whitelist.txt", "post_processor.fst",
                                                "tagger.fst", "verbalizer.fst", "whitelist_words.txt")]
_GROUPS = {
    "FLUX.3-Image-Klein-GGUF/flux-3-image-klein-files.gguf":
        ("FLUX.3-Image-Klein-GGUF", ["flux-3-image-klein-system-prompts.json"]),
    **{f"KittenASR-{size}-GGUF/kitten-asr-{size.lower()}-files.gguf":
       (f"KittenASR-{size}-GGUF", [f"{tag}/manifest.json" for tag in ("bf16", "int4", "int8")])
       for size in ("Tiny", "Small-Enhanced", "Medium-Enhanced")},
    "IndicConformer-600M-GGUF/indic-conformer-600m-files.gguf":  # the engine checks the catalog's revision in these
        ("IndicConformer-600M-GGUF",
         [f"{tag}/vc_pack/manifest.json" for tag in ("f32", "bf16", "f16", "q8_0", "q4_k")]),
    "KittenTTS-0.8-GGUF/kitten-tts-0.8-files.gguf": ("KittenTTS-0.8-GGUF", ["phonemizer-data-en.tar"]),
    "KittenTTS-2-GGUF/ternary/kitten-tts-2-ternary-files.gguf":
        ("KittenTTS-2-GGUF/ternary", ["config.json", *_TERNARY, "native/tokenizer.json"]),
    "Kyutai-TTS-1.6B-GGUF/kyutai-tts-1.6b-files.gguf":
        ("Kyutai-TTS-1.6B-GGUF", ["kyutai_pack.json", "kyutai-tts-1.6b-tokenizer.model"]),
    "LTX-2.5-GGUF/ltx-2.5-files.gguf": ("LTX-2.5-GGUF", ["ltx-2.5-tokenizer.json"]),
    "Mithi-V1-Flash-GGUF/mithi-v1-flash-files.gguf": ("Mithi-V1-Flash-GGUF", ["mithi-v1-flash-f32-data.zip"]),
    "Qwen-Image-2.1-GGUF/shared/qwen-image-2.1-files.gguf":
        ("Qwen-Image-2.1-GGUF/shared", ["processor/tokenizer.json", "vae/config.json"]),
    "SanoTTS-GGUF/sano-amy-files.gguf": ("SanoTTS-GGUF", ["amy/config.json", "espeak/espeak-ng-data.tar"]),
    "VieNeu-TTS-v3-Turbo-GGUF/vieneu-tts-v3-turbo-files.gguf":
        ("VieNeu-TTS-v3-Turbo-GGUF",
         ["cpu/model.json", "cpu/tokenizer.json", "cpu/voices.tsv", "rocm/tokenizer.json", "sea_g2p.bin"]),
}
PACKS = {pack: [f"{folder}/{name}" for name in names] for pack, (folder, names) in _GROUPS.items()}


def write_pack(path, files):
    """files: {name: bytes}. A GGUF v3 with no tensors; the same files give the same bytes."""
    def text(value):
        raw = value.encode()
        return struct.pack("<Q", len(raw)) + raw

    def array(key, item, count, body):
        return text(key) + struct.pack("<IIQ", 9, item, count) + body

    offsets = [0]
    for value in files.values():
        offsets.append(offsets[-1] + len(value))
    head = [b"GGUF", struct.pack("<IQQ", 3, 0, 4),
            text("general.architecture") + struct.pack("<I", 8) + text("files"),
            array("audiocpp.embedded_files.names", 8, len(files), b"".join(map(text, files))),
            array("audiocpp.embedded_files.offsets", 10, len(offsets), struct.pack(f"<{len(offsets)}Q", *offsets))]
    with path.open("wb") as stream:
        stream.write(b"".join(head))
        stream.write(array("audiocpp.embedded_files.data", 0, offsets[-1], b""))
        for value in files.values():
            stream.write(value)
        stream.write(bytes(-stream.tell() % 32))


def build(out):
    release = json.loads(_PIN.read_text(encoding="utf-8"))
    for pack, names in PACKS.items():
        files = {}
        for name in names:
            source = out / ".files" / name
            digest = release["sha256"][name]
            if not source.is_file() or sha256(source) != digest:
                source.parent.mkdir(parents=True, exist_ok=True)
                source.unlink(missing_ok=True)
                fetch_gguf(release["repository"], release_revision(name), name, source, digest)
                if sha256(source) != digest:
                    raise ValueError(f"SHA256 mismatch for {name}")
            files[name] = source.read_bytes()
        target = out / pack
        target.parent.mkdir(parents=True, exist_ok=True)
        write_pack(target, files)
        assert all(embedded_file(target, name) == value for name, value in files.items())
        print(f"{sha256(target)}  {target.stat().st_size:>10}  {pack}")


def pin(out, commit):
    if len(commit) != 40 or set(commit) - set("0123456789abcdef"):
        raise SystemExit("COMMIT must be the 40-character Hugging Face commit that holds the packs")
    release = json.loads(_PIN.read_text(encoding="utf-8"))
    for pack, names in PACKS.items():
        for name in names:
            if hashlib.sha256(embedded_file(out / pack, name)).hexdigest() != release["sha256"][name]:
                raise ValueError(f"{pack} does not hold the pinned {name}")
        release["sha256"][pack] = sha256(out / pack)
        release["sizes"][pack] = (out / pack).stat().st_size
        release["file_revisions"][pack] = commit
        release.setdefault("packed", {}).update(dict.fromkeys(names, pack))
    for key in ("file_revisions", "packed"):  # sorted already; the other maps keep their order
        release[key] = dict(sorted(release[key].items()))
    _PIN.write_text(json.dumps(release, indent=2) + "\n", encoding="utf-8")
    print(f"pinned {len(PACKS)} packs carrying {len(release['packed'])} files at {commit}")


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("out", type=Path)
    parser.add_argument("--pin", metavar="COMMIT")
    args = parser.parse_args()
    pin(args.out, args.pin) if args.pin else build(args.out)


if __name__ == "__main__":
    main()
