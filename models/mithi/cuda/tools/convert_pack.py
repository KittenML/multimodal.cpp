"""Offline converter: publisher Mithi assets -> one Multimodal.cpp Mithi pack (mithi.vcmp) + optional goldens.

Runs once per model revision on a build host with the reference env (torch). Never in the serving path.

Pack format (VCMP1): b"VCMP1\\0\\0\\0" | u64 header_len | JSON header | pad to 64 | tensor data (each 64-byte aligned).
Header: {"tensors": {name: {"offset": int, "shape": [...], "dtype": "f32"}}, "meta": {...}}. All weights are fp32:
the publisher stores bf16 and load_state_dict widens to fp32 exactly, and weight norm is folded with
remove_parametrizations(leave_parametrized=True) (the same _weight_norm value the reference computes each forward).

Goldens (--golden-fixtures F --golden-n N --golden-out DIR): per fixture, the front-end record and the reference's
stage tensors (word vectors, writer memory H, codes, dec_ids, draw count, asr, f0/en, audio) via forward hooks on the
unmodified reference, so the C++ engine can be checked stage by stage (teacher-forced).
"""
import argparse
import hashlib
import json
import os
import struct
import sys
from pathlib import Path

import numpy as np


def load_reference(assets, device):
    sys.path.insert(0, assets)
    import torch
    from mithi_tts import Mithi
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    m = Mithi(assets, device=device)
    return m


def fold_weight_norm(module):
    from torch.nn.utils import parametrize
    n = 0
    for mod in list(module.modules()):
        if parametrize.is_parametrized(mod):
            for name in list(mod.parametrizations.keys()):
                parametrize.remove_parametrizations(mod, name, leave_parametrized=True)
                n += 1
    return n


def write_pack(path, tensors, meta):
    hdr = {"tensors": {}, "meta": meta}
    off = 0
    blobs = []
    for name, arr in tensors.items():
        a = np.ascontiguousarray(arr, dtype=np.float32)
        off = (off + 63) // 64 * 64
        hdr["tensors"][name] = {"offset": off, "shape": list(a.shape), "dtype": "f32"}
        blobs.append((off, a))
        off += a.nbytes
    hj = json.dumps(hdr, sort_keys=True).encode()
    base = (16 + len(hj) + 63) // 64 * 64
    with open(path, "wb") as f:
        f.write(b"VCMP1\0\0\0")
        f.write(struct.pack("<Q", len(hj)))
        f.write(hj)
        f.write(b"\0" * (base - 16 - len(hj)))
        pos = 0
        for o, a in blobs:
            if o > pos:
                f.write(b"\0" * (o - pos))
            f.write(a.tobytes())
            pos = o + a.nbytes
    h = hashlib.sha256(open(path, "rb").read()).hexdigest()
    return h


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--assets", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--golden-fixtures")
    ap.add_argument("--golden-n", type=int, default=0)
    ap.add_argument("--golden-start", type=int, default=0)
    ap.add_argument("--golden-out")
    ap.add_argument("--lang", default="en")
    ap.add_argument("--voice", default="charvi")
    args = ap.parse_args()
    import torch
    m = load_reference(args.assets, args.device)
    n_folded = fold_weight_norm(m.kokoro)
    tensors = {}
    for prefix, mod in (("kokoro.", m.kokoro), ("writer.", m.writer), ("bert.", m.text_enc.bert)):
        for k, v in mod.state_dict().items():
            tensors[prefix + k] = v.detach().float().cpu().numpy()
    for v, t in m.packs.items():
        tensors["voice." + v] = t.detach().float().cpu().numpy().reshape(t.shape[0], -1)
    tensors["stft.window"] = m.kokoro.decoder.generator.stft.window.float().cpu().numpy()
    from mithi_tts import frontend as fe
    from mithi_tts.prosody import WRITER_LANGS, REL_CLASSES, ABS_CLASSES
    asset_manifest = Path(args.assets) / "asset-manifest.json"
    if not asset_manifest.is_file():
        asset_manifest = Path(args.assets) / "sources.json"
    meta = {
        "format": "mithi-vcmp-1", "model": "Oomni/mithi-v1-flash", "voices": m.voices,
        "writer_langs": WRITER_LANGS, "settings": m.settings, "rel_classes": REL_CLASSES, "abs_classes": ABS_CLASSES,
        "pause_ids": sorted(fe.PAUSE_IDS), "breath_id": fe.BREATH_ID, "n_weight_norm_folded": n_folded,
        "asset_manifest_sha256": hashlib.sha256(asset_manifest.read_bytes()).hexdigest(),
        "torch": torch.__version__,
    }
    sha = write_pack(args.out, tensors, meta)
    with open(args.out + ".sha256", "w") as f:
        f.write(sha + "\n")
    print(json.dumps({"pack": args.out, "sha256": sha, "tensors": len(tensors), "folded": n_folded}))
    if args.golden_fixtures and args.golden_n:
        dump_goldens(m, args)


def dump_goldens(m, args):
    """Teacher-forcing goldens from the unmodified reference (hooks only read tensors)."""
    import torch
    from mithi_tts import frontend as fe
    from mithi_tts.prosody import P5_COLS, WRITER_LANGS, decode
    os.makedirs(args.golden_out, exist_ok=True)
    rows = [json.loads(x) for x in open(args.golden_fixtures, encoding="utf-8") if x.strip()]
    rows = rows[args.golden_start:args.golden_start + args.golden_n]
    cap = {}
    hooks = [
        m.writer.register_forward_hook(lambda mod, inp, out: None),
    ]
    orig_read, orig_sample = m.writer.read, m.writer.sample
    orig_wv = m.text_enc.word_vectors
    orig_te = m.kokoro.text_encoder.forward
    orig_dec = m.kokoro.decoder.forward

    def read(*a, **k):
        H = orig_read(*a, **k)
        cap["H"] = H[0].float().cpu().numpy()
        return H

    def sample(*a, **k):
        g = torch.cuda.default_generators[0] if torch.cuda.is_available() else None
        o0 = g.get_offset() if g is not None else 0
        dec_ids, codes = orig_sample(*a, **k)
        cap["n_draws"] = (g.get_offset() - o0) // 4 if g is not None else -1
        cap["dec_ids"] = dec_ids.cpu().numpy().astype(np.int64)
        cap["codes"] = codes.cpu().numpy().astype(np.int64)
        return dec_ids, codes

    def wv(text):
        out, words = orig_wv(text)
        cap["wv"] = out.float().cpu().numpy()
        ids, owner = m.text_enc.pieces(text.split())
        cap["bert_ids"] = ids.cpu().numpy().astype(np.int64)
        cap["bert_owner"] = owner.cpu().numpy().astype(np.int64)
        return out, words

    def te(*a, **k):
        out = orig_te(*a, **k)
        cap["te"] = out[0].float().cpu().numpy()
        return out

    def dec(asr, F0, N, s):
        cap["asr"] = asr[0].float().cpu().numpy()
        cap["f0"] = F0[0].float().cpu().numpy()
        cap["en"] = N[0].float().cpu().numpy()
        cap["style"] = s[0].float().cpu().numpy()
        out = orig_dec(asr, F0, N, s)
        return out

    m.writer.read, m.writer.sample = read, sample
    m.text_enc.word_vectors = wv
    m.kokoro.text_encoder.forward = te
    m.kokoro.decoder.forward = dec
    index = []
    for r in rows:
        text, fid = r["text"], r.get("id", str(len(index)))
        pieces = m.split(text, args.lang)
        for pi, p in enumerate(pieces):
            cap.clear()
            norm, ps = fe.phonemes(p, args.lang)
            ids = [0, *[i for i in map(m.vocab.get, ps) if i is not None], 0]
            words = fe.words_of(p, norm)
            tok_word, n_groups = fe.token_words(ids)
            audio = m.synth_sentence(p, args.lang, args.voice, m.settings["seed"])
            name = f"{fid}-p{pi}"
            arrays = {k: v for k, v in cap.items() if isinstance(v, np.ndarray)}
            arrays["audio"] = audio.astype(np.float32)
            np.savez(os.path.join(args.golden_out, name + ".npz"), **arrays)
            # raw binaries for the C++ teacher-forced decoder check (mithi_cuda_cli teacher)
            cap["dec_ids"].astype(np.int32).tofile(os.path.join(args.golden_out, name + ".dec_ids.i32"))
            cap["codes"].astype(np.int32).tofile(os.path.join(args.golden_out, name + ".codes.i32"))
            arrays["audio"].astype(np.float32).tofile(os.path.join(args.golden_out, name + ".audio.f32"))
            index.append({"name": name, "fixture": fid, "piece": pi, "text": p, "lang": args.lang, "voice": args.voice,
                          "seed": m.settings["seed"], "ps_len": len(ps), "ids": ids, "words": words,
                          "tok_word": tok_word, "n_groups": n_groups, "n_draws": int(cap.get("n_draws", -1)),
                          "word_path": n_groups == len(words)})
    with open(os.path.join(args.golden_out, "index.json"), "w") as f:
        json.dump(index, f)
    with open(os.path.join(args.golden_out, "fixtures.jsonl"), "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps({"id": r.get("id"), "text": r["text"]}, ensure_ascii=False) + "\n")
    print(json.dumps({"goldens": len(index), "dir": args.golden_out}))
    for h in hooks:
        h.remove()


if __name__ == "__main__":
    main()
