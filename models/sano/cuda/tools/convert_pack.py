#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only (Multimodal.cpp GPL build; Sano plugin)
"""Convert the shipped Sano package (manifest.json + weights.fp16.bin +
piper-phoneme-config.json) into a flat pack the C++ engine reads without JSON.

Output directory:
  weights.fp16.bin   byte copy of the shipped blob (sha256 checked)
  index.tsv          name<TAB>ndim<TAB>d0,d1,..<TAB>offset<TAB>nbytes  (component-prefixed names)
  phonemes.tsv       hex(utf8 bytes)<TAB>id   (first id of each phoneme_id_map entry)
  config.tsv         key<TAB>value
"""
import argparse
import hashlib
import json
import shutil
from pathlib import Path


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--package", required=True, help="amy-en-1p46m directory")
    p.add_argument("--output", required=True)
    a = p.parse_args()
    src, out = Path(a.package), Path(a.output)
    out.mkdir(parents=True, exist_ok=True)
    manifest = json.loads((src / "manifest.json").read_text())
    blob = (src / manifest["weights_file"]).read_bytes()
    if hashlib.sha256(blob).hexdigest() != manifest["weights_sha256"]:
        raise SystemExit("weights sha256 mismatch")
    shutil.copyfile(src / manifest["weights_file"], out / "weights.fp16.bin")
    rows = []
    for component, part in manifest["components"].items():
        for t in part["tensors"]:
            if t["dtype"] != "float16":
                raise SystemExit("unexpected dtype " + t["dtype"])
            raw = blob[t["offset_bytes"]:t["offset_bytes"] + t["nbytes"]]
            if hashlib.sha256(raw).hexdigest() != t["sha256"]:
                raise SystemExit("tensor sha mismatch " + t["name"])
            rows.append(f'{component}.{t["name"]}\t{len(t["shape"])}\t{",".join(map(str, t["shape"]))}\t{t["offset_bytes"]}\t{t["nbytes"]}')
    (out / "index.tsv").write_text("\n".join(rows) + "\n")
    phon = json.loads((src / "piper-phoneme-config.json").read_text())
    lines = [f'{k.encode("utf-8").hex()}\t{v[0]}' for k, v in phon["phoneme_id_map"].items()]
    (out / "phonemes.tsv").write_text("\n".join(lines) + "\n")
    dur = manifest["components"]["duration"]["config"]
    ac = manifest["components"]["acoustic"]["config"]
    dec = manifest["components"]["decoder"]["config"]
    cfg = {
        "sample_rate": manifest["sample_rate"], "hop_length": manifest["hop_length"],
        "duration_length_scale": manifest["inference"]["duration_length_scale"],
        "espeak_voice": phon["espeak"]["voice"],
        "duration_vocab": dur["vocab_size"], "duration_hidden": dur["hidden"], "duration_depth": dur["depth"],
        "duration_kernel": dur["kernel_size"], "duration_max_tokens": dur["max_tokens"],
        "duration_max_frames": dur["max_duration"],
        "acoustic_vocab": ac["vocab_size"], "acoustic_hidden": ac["hidden"], "acoustic_depth": ac["depth"],
        "acoustic_token_depth": ac["token_depth"], "acoustic_kernel": ac["kernel_size"],
        "acoustic_out_channels": ac["out_channels"],
        "channels": ",".join(map(str, dec["channels"])),
        "weights_sha256": manifest["weights_sha256"], "package": manifest["package_name"],
    }
    for key in ("architecture",):
        if ac.get(key) != "token_context" or dur.get(key) != "duration_conv":
            raise SystemExit("unsupported architecture")
    if dec.get("variant") != "piperlite" or int(dec.get("post_filter_channels") or 0) != 0:
        raise SystemExit("unsupported decoder variant/post filter")
    (out / "config.tsv").write_text("".join(f"{k}\t{v}\n" for k, v in cfg.items()))
    print(json.dumps({"tensors": len(rows), "output": str(out)}))


if __name__ == "__main__":
    main()
