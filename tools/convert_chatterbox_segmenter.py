#!/usr/bin/env python3
"""spacy-pkuseg's default model (MIT) -> pkuseg-zh.gguf, the Chinese word segmenter that models/chatterbox reads.

    python convert_chatterbox_segmenter.py --model DIR --dictionary default.pkl --out DIR

--model is the unpacked spacy_ontonotes.zip of spacy-pkuseg's release v0.0.26 (features.msgpack, weights.npz);
--dictionary is spacy_pkuseg/dicts/default.pkl of spacy-pkuseg 1.0.2. Needs gguf, msgpack and numpy.

The strings are newline-joined byte tensors, read in one go: a feature's line number is its row in the weights. The
weights are stored in F32; the words found are the same as with the publisher's F64 (tests in the pull request).
"""
import argparse
import pickle
from pathlib import Path

import gguf
import msgpack
import numpy as np


class StringsOnly(pickle.Unpickler):
    """The word list is one pickled string; anything else in the file is refused."""

    def find_class(self, module, name):
        raise pickle.UnpicklingError(f"the dictionary must hold text only, not {module}.{name}")


def blob(lines):
    assert not any("\n" in line for line in lines)
    return np.frombuffer("\n".join(lines).encode("utf-8"), np.int8)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", type=Path, required=True)
    ap.add_argument("--dictionary", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    features = msgpack.unpackb((args.model / "features.msgpack").read_bytes(), strict_map_key=False)
    index = features["feature_to_idx"]
    names = sorted(index, key=index.get)
    assert [index[name] for name in names] == list(range(len(names)))
    tags = sorted(features["tag_to_idx"], key=features["tag_to_idx"].get)
    saved = np.load(args.model / "weights.npz", allow_pickle=False)
    assert saved["sizes"].tolist() == [len(tags), len(names)] and saved["w"].size == len(tags) * (len(names) + len(tags))
    with args.dictionary.open("rb") as file:
        words = StringsOnly(file).load().strip().split("\n")
    assert "" not in features["unigram"]

    args.out.mkdir(parents=True, exist_ok=True)
    path = args.out / "pkuseg-zh.gguf"
    writer = gguf.GGUFWriter(str(path), "pkuseg")
    writer.add_string("general.name", "pkuseg-zh")
    writer.add_string("general.license", "mit")
    writer.add_array("pkuseg.tags", tags)
    writer.add_tensor("features", blob(names))
    writer.add_tensor("unigram", blob(sorted(features["unigram"])))
    writer.add_tensor("dictionary", blob(words))
    writer.add_tensor("weights", saved["w"].astype(np.float32))
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()
    print(path, path.stat().st_size, "bytes", len(names), "features")


if __name__ == "__main__":
    main()
