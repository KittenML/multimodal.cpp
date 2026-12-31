#!/usr/bin/env python3
"""Build the Multimodal.cpp Mithi model pack (offline, once per model revision; never in the serving path).

  <out>/mithi_small.msw               IndicBERT, prosody writer, Kokoro text encoder, SineGen l_linear, voice packs (MSW1)
  <out>/mithi_decoder_fp32_arch.json  decoder blocks + generator + iSTFT graph for the tts08 CPU interpreter
  <out>/mithi_decoder_fp32.bin        (tools/export_mithi_decoder.py, weight norm folded by torch's parametrization)
  <out>/manifest.json                 voices, languages, inference settings, token constants, SHA-256 of every file

MSW1 (shared with the phone lane, models/mithi/phone/tools/export_e2e.py): "MSW1" u32 count, then per tensor: u16
name_len, name, u8 dtype (0 f32, 1 bf16), u8 ndim, i32 dims[ndim], data (little endian). A tensor is stored bf16 only
when every value is exactly a bf16 value (the checkpoint stores bf16), so widening it back is exact.

usage: export_mithi_pack.py --assets assets/mithi --out path/to/pack
"""
import argparse
import hashlib
import json
import locale
import os
import struct
import subprocess
import sys

import numpy as np


class MSW:
    def __init__(self):
        self.items = []

    def add(self, name, t, allow_bf16=True):
        a = np.ascontiguousarray(t.detach().float().cpu().numpy() if hasattr(t, "detach") else np.asarray(t, np.float32))
        a = a.astype(np.float32)
        u = a.view(np.uint32)
        bf = allow_bf16 and a.size > 0 and bool(np.all((u & 0xFFFF) == 0))
        data = (u >> 16).astype(np.uint16).tobytes() if bf else a.tobytes()
        nb = name.encode()
        self.items.append(struct.pack("<H", len(nb)) + nb + struct.pack("<BB", 1 if bf else 0, a.ndim)
                          + struct.pack("<" + "i" * a.ndim, *a.shape) + data)

    def write(self, path):
        with open(path, "wb") as f:
            f.write(b"MSW1" + struct.pack("<I", len(self.items)))
            for it in self.items:
                f.write(it)



def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def main():
    if sys.platform == "win32":
        locale.setlocale(locale.LC_CTYPE, ".UTF8")  # sentencepiece opens narrow paths, as under C:\\Users\\jörg
    ap = argparse.ArgumentParser()
    ap.add_argument("--assets", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    import torch
    from torch.nn.utils import parametrize
    sys.path.insert(0, a.assets)
    from mithi_tts import Mithi
    m = Mithi(a.assets, device="cpu")
    w = MSW()
    # ---------------- IndicBERT (ALBERT, one shared layer group)
    b = m.text_enc.bert
    cfg = b.config
    assert cfg.hidden_act == "gelu" and cfg.num_hidden_groups == 1 and cfg.inner_group_num == 1
    e = b.embeddings
    w.add("bert.word", e.word_embeddings.weight)
    w.add("bert.pos", e.position_embeddings.weight)
    w.add("bert.type", e.token_type_embeddings.weight)
    w.add("bert.emb_ln.w", e.LayerNorm.weight)
    w.add("bert.emb_ln.b", e.LayerNorm.bias)
    w.add("bert.map.w", b.encoder.embedding_hidden_mapping_in.weight)
    w.add("bert.map.b", b.encoder.embedding_hidden_mapping_in.bias)
    L = b.encoder.albert_layer_groups[0].albert_layers[0]
    at = L.attention
    for n, mod in (("q", at.query), ("k", at.key), ("v", at.value), ("o", at.dense), ("ffn", L.ffn), ("ffo", L.ffn_output)):
        w.add(f"bert.{n}.w", mod.weight)
        w.add(f"bert.{n}.b", mod.bias)
    w.add("bert.attn_ln.w", at.LayerNorm.weight)
    w.add("bert.attn_ln.b", at.LayerNorm.bias)
    w.add("bert.full_ln.w", L.full_layer_layer_norm.weight)
    w.add("bert.full_ln.b", L.full_layer_layer_norm.bias)
    # ---------------- prosody writer
    wr = m.writer
    d = wr.d
    w.add("wr.tok", wr.tok.weight)
    w.add("wr.word.w", wr.word.weight)
    w.add("wr.word.b", wr.word.bias)
    w.add("wr.no_word", wr.no_word)
    w.add("wr.spk", wr.spk.weight)
    w.add("wr.lang", wr.lang.weight)
    w.add("wr.enc_pos.w", wr.enc_pos.weight)
    w.add("wr.enc_pos.b", wr.enc_pos.bias)
    for l, E in enumerate(wr.enc.layers):
        p = f"wr.enc.{l}."
        w.add(p + "qkv.w", E.self_attn.in_proj_weight)
        w.add(p + "qkv.b", E.self_attn.in_proj_bias)
        w.add(p + "o.w", E.self_attn.out_proj.weight)
        w.add(p + "o.b", E.self_attn.out_proj.bias)
        w.add(p + "ff1.w", E.linear1.weight)
        w.add(p + "ff1.b", E.linear1.bias)
        w.add(p + "ff2.w", E.linear2.weight)
        w.add(p + "ff2.b", E.linear2.bias)
        for n in ("norm1", "norm2"):
            w.add(p + n + ".w", getattr(E, n).weight)
            w.add(p + n + ".b", getattr(E, n).bias)
    w.add("wr.enc_norm.w", wr.enc_norm.weight)
    w.add("wr.enc_norm.b", wr.enc_norm.bias)
    w.add("wr.start", wr.start)
    w.add("wr.dec_norm.w", wr.dec_norm.weight)
    w.add("wr.dec_norm.b", wr.dec_norm.bias)
    for l, D in enumerate(wr.dec.layers):
        p = f"wr.dec.{l}."
        for n in ("norm1", "norm2", "norm3"):
            w.add(p + n + ".w", getattr(D, n).weight)
            w.add(p + n + ".b", getattr(D, n).bias)
        w.add(p + "qkv.w", D.self_attn.in_proj_weight)
        w.add(p + "qkv.b", D.self_attn.in_proj_bias)
        w.add(p + "o.w", D.self_attn.out_proj.weight)
        w.add(p + "o.b", D.self_attn.out_proj.bias)
        ip, ib = D.multihead_attn.in_proj_weight, D.multihead_attn.in_proj_bias
        w.add(p + "ca_q.w", ip[:d])
        w.add(p + "ca_q.b", ib[:d])
        w.add(p + "ca_k.w", ip[d:2 * d])
        w.add(p + "ca_k.b", ib[d:2 * d])
        w.add(p + "ca_v.w", ip[2 * d:])
        w.add(p + "ca_v.b", ib[2 * d:])
        w.add(p + "ca_o.w", D.multihead_attn.out_proj.weight)
        w.add(p + "ca_o.b", D.multihead_attn.out_proj.bias)
        w.add(p + "ff1.w", D.linear1.weight)
        w.add(p + "ff1.b", D.linear1.bias)
        w.add(p + "ff2.w", D.linear2.weight)
        w.add(p + "ff2.b", D.linear2.bias)
    for k, head in enumerate(wr.depth):
        w.add(f"wr.depth.{k}.0.w", head[0].weight)
        w.add(f"wr.depth.{k}.0.b", head[0].bias)
        w.add(f"wr.depth.{k}.2.w", head[2].weight)
        w.add(f"wr.depth.{k}.2.b", head[2].bias)
        w.add(f"wr.code_emb.{k}", wr.code_emb[k].weight)
    # ---------------- Kokoro text encoder (weight norm folded with torch's own parametrization)
    te = m.kokoro.text_encoder
    w.add("te.emb", te.embedding.weight)
    for i, c in enumerate(te.cnn):
        conv, ln = c[0], c[1]
        with torch.no_grad():
            wt = conv.weight if not parametrize.is_parametrized(conv, "weight") else conv.parametrizations.weight()
        w.add(f"te.cnn.{i}.w", wt, allow_bf16=False)
        w.add(f"te.cnn.{i}.b", conv.bias)
        w.add(f"te.cnn.{i}.g", ln.gamma)
        w.add(f"te.cnn.{i}.beta", ln.beta)
    for sfx in ("", "_reverse"):
        for n in ("weight_ih_l0", "weight_hh_l0", "bias_ih_l0", "bias_hh_l0"):
            w.add(f"te.lstm.{n}{sfx}", getattr(te.lstm, n + sfx))
    # ---------------- SineGen merge + voice packs
    src = m.kokoro.decoder.generator.m_source
    w.add("src.l_linear.w", src.l_linear.weight)
    w.add("src.l_linear.b", src.l_linear.bias)
    for v in m.voices:
        w.add(f"pack.{v}", m.packs[v].reshape(m.packs[v].shape[0], -1), allow_bf16=False)
    os.makedirs(a.out, exist_ok=True)
    path = os.path.join(a.out, "mithi_small.msw")
    w.write(path)
    here = os.path.dirname(os.path.abspath(__file__))
    subprocess.run([sys.executable, os.path.join(here, "export_mithi_decoder.py"), "--assets", a.assets, "--out", a.out],
                   check=True)
    from mithi_tts import frontend as fe
    from mithi_tts.prosody import WRITER_LANGS
    files = ["mithi_small.msw", "mithi_decoder_fp32_arch.json", "mithi_decoder_fp32.bin"]
    man = {
        "format": "multimodal-mithi-pack-1",
        "model": "Oomni/mithi-v1-flash",
        "asset_manifest_sha256": sha256(os.path.join(a.assets, "asset-manifest.json"))
        if os.path.exists(os.path.join(a.assets, "asset-manifest.json")) else None,
        "voices": list(m.voices),
        "languages": list(fe.LANGS),
        "writer_langs": list(WRITER_LANGS),
        "settings": dict(m.settings),
        "pause_ids": sorted(int(x) for x in fe.PAUSE_IDS),
        "breath_id": int(fe.BREATH_ID),
        "pack_rows": {v: int(m.packs[v].shape[0]) for v in m.voices},
        "sample_rate": 24000,
        "files": {f: sha256(os.path.join(a.out, f)) for f in files},
    }
    json.dump(man, open(os.path.join(a.out, "manifest.json"), "w"), indent=1)
    print(json.dumps({"pack": a.out, "tensors": len(w.items), "voices": m.voices, "files": man["files"]}))


if __name__ == "__main__":
    main()
