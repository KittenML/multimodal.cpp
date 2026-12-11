#!/usr/bin/env python3
"""Export everything the native Mithi phone pipeline (src/mithi_e2e.cpp) needs besides the tts08 decoder graph.

  <out>/mithi_small.msw   IndicBERT (ALBERT), prosody writer (encoder + decoder + 13 depth heads), Kokoro text encoder
                          (weight norm folded by torch's parametrization), voice packs, SineGen l_linear.
                          Format MSW1: "MSW1" u32 count, then per tensor: u16 name_len, name, u8 dtype (0 f32, 1 bf16),
                          u8 ndim, i32 dims[ndim], data (little endian). A tensor is stored bf16 only when every value
                          is exactly a bf16 value (the checkpoint stores bf16), so widening it back is exact.
  <fixtures>/<id>/fe.txt  front-end products per fixture (from e2e.json written by capture_fixtures.py): phoneme ids,
                          token->word map, SentencePiece ids/owners, speaker, language, style row, seed, settings.
The frontend exporters handle the Maya normalizer, Misaki and eSpeak G2P, and SentencePiece assets.

usage: export_e2e.py --assets assets/mithi --out DIR --fixtures FXDIR [FXDIR...]
"""
import argparse
import json
import os
import struct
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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--assets", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--fixtures", nargs="+", default=[])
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
    print(json.dumps({"msw": path, "tensors": len(w.items), "bytes": os.path.getsize(path), "voices": m.voices}))
    s = m.settings
    for fxd in a.fixtures:
        for line in open(os.path.join(fxd, "fixtures.idx")):
            fid = line.split()[0]
            e2 = json.load(open(os.path.join(fxd, fid, "e2e.json")))
            L = []
            put = lambda k, v: L.append(f"{k} {len(v)} " + " ".join(str(int(x)) for x in v))
            put("ids", e2["ids"])
            put("tok_word", e2["tok_word"])
            L.append(f"has_words {int(e2['has_words'])}")
            L.append(f"n_words {len(e2['words'])}")
            put("sp_ids", e2["sp_ids"] or [])
            put("sp_owner", e2["sp_owner"] or [])
            L.append(f"spk {e2['spk_index']}")
            L.append(f"lang {e2['lang_index']}")
            L.append(f"style_row {e2['style_row']}")
            L.append(f"seed {e2['seed']}")
            put("pause_ids", e2["pause_ids"])
            L.append(f"breath_id {e2['breath_id']}")
            L.append(f"settings {s['writer_temp']!r} {s['writer_top_p']!r} {s['voicing_temp']!r} {s['edge_max']} {s['pitch_shift']!r}")
            put("ref_dec_ids", e2["dec_ids"])
            put("ref_codes", [c for row in e2["codes"] for c in row])
            open(os.path.join(fxd, fid, "fe.txt"), "w").write("\n".join(L) + "\n")
        print("fe.txt written for", fxd)


if __name__ == "__main__":
    main()
