"""Build the Multimodal.cpp Chatterbox Turbo CPU pack (one safetensors file) from the pinned upstream checkpoint.

Offline conversion only (never in the serving path). Runs in the reference environment because it loads the
model the same way the reference does (ChatterboxTurboTTS.from_local), so every tensor is the one the reference
uses (weight_norm folded to the effective weight, exactly as torch computes it at inference).

Everything constant for the bundled voice is materialised here (TURBO-12 voice-prefix materialiser):
  - T3 conditioning prefix rows (speaker projection + prompt speech tokens), computed by the reference's own
    prepare_input_embeds;
  - S3Gen speaker projection spks = affine(normalize(embedding)), prompt tokens, prompt mel;
  - the meanflow time vectors of both CFM steps (t, r) = (0, 0.5), (0.5, 1): the reference's own
    time_embeddings -> time_mlp -> time_embed_mixer -> Mish -> stacked resnet time projections.

Usage (reference env):
  python make_pack.py --assets ASSETS --out turbo-cpu.vcpack
"""
from __future__ import annotations

import argparse
import hashlib
import json
import struct
import sys
import time
import unicodedata
from pathlib import Path

import numpy as np


class Writer:
    def __init__(self):
        self.t = {}

    def add(self, name, arr, dtype=None):
        a = np.ascontiguousarray(arr)
        if dtype is not None:
            a = a.astype(dtype)
        if a.dtype == np.float64:
            a = a.astype(np.float32)
        if a.dtype == np.int64:
            a = a.astype(np.int32)
        assert a.dtype in (np.float32, np.int32, np.uint8), (name, a.dtype)
        assert name not in self.t, name
        self.t[name] = a

    def write(self, path, meta):
        dmap = {np.dtype(np.float32): "F32", np.dtype(np.int32): "I32", np.dtype(np.uint8): "U8"}
        header, off = {}, 0
        names = sorted(self.t)
        pads = {}
        for n in names:
            a = self.t[n]
            nb = a.nbytes
            header[n] = {"dtype": dmap[a.dtype], "shape": list(a.shape), "data_offsets": [off, off + nb]}
            pads[n] = (64 - nb % 64) % 64  # every tensor starts 64-byte aligned (our reader; not strict safetensors)
            off += nb + pads[n]
        header["__metadata__"] = {k: (v if isinstance(v, str) else json.dumps(v)) for k, v in meta.items()}
        hj = json.dumps(header, separators=(",", ":")).encode()
        pad = (64 - (8 + len(hj)) % 64) % 64  # data section starts 64-byte aligned
        hj += b" " * pad
        h = hashlib.sha256()
        with open(path, "wb") as f:
            f.write(struct.pack("<Q", len(hj)))
            f.write(hj)
            h.update(struct.pack("<Q", len(hj)))
            h.update(hj)
            for n in names:
                b = self.t[n].tobytes() + b"\0" * pads[n]
                f.write(b)
                h.update(b)
        return h.hexdigest()


def t(x):
    return x.detach().to("cpu").float().contiguous().numpy()


def conv_w(conv):
    """torch Conv1d weight [Co][Ci][K] (effective, weight_norm folded) -> [Co][K][Ci] (im2col column order)."""
    W = t(conv.weight)
    return np.ascontiguousarray(W.transpose(0, 2, 1))


def conv_geom(conv):
    return np.array([conv.kernel_size[0], conv.in_channels, conv.out_channels, conv.stride[0],
                     conv.padding[0] if isinstance(conv.padding, tuple) else conv.padding, conv.dilation[0]], np.int32)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--board", type=Path, help=argparse.SUPPRESS)
    ap.add_argument("--assets", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    if a.board:
        sys.path.insert(0, str(a.board))
    import torch
    torch.set_num_threads(1)  # derived tensors (prefix rows, time vectors) computed with one thread: reproducible
    from chatterbox.tts_turbo import ChatterboxTurboTTS
    import chatterbox
    import perth

    t0 = time.time()
    m = ChatterboxTurboTTS.from_local(a.assets, device="cpu")
    W = Writer()
    meta = {"format": "multimodal-turbo-cpu-pack", "version": "1"}

    # ---------------- T3 ----------------
    t3 = m.t3
    cfg = t3.cfg
    assert cfg.activation_function == "gelu_new" and cfg.layer_norm_epsilon == 1e-5
    assert t3.hp.input_pos_emb is None
    tf = t3.tfmr
    for i, blk in enumerate(tf.h):
        p = f"t3.h.{i}."
        W.add(p + "ln1_w", t(blk.ln_1.weight)); W.add(p + "ln1_b", t(blk.ln_1.bias))
        W.add(p + "attn_w", t(blk.attn.c_attn.weight)); W.add(p + "attn_b", t(blk.attn.c_attn.bias))
        W.add(p + "aproj_w", t(blk.attn.c_proj.weight)); W.add(p + "aproj_b", t(blk.attn.c_proj.bias))
        W.add(p + "ln2_w", t(blk.ln_2.weight)); W.add(p + "ln2_b", t(blk.ln_2.bias))
        W.add(p + "fc_w", t(blk.mlp.c_fc.weight)); W.add(p + "fc_b", t(blk.mlp.c_fc.bias))
        W.add(p + "mproj_w", t(blk.mlp.c_proj.weight)); W.add(p + "mproj_b", t(blk.mlp.c_proj.bias))
    W.add("t3.wpe", t(tf.wpe.weight))
    W.add("t3.lnf_w", t(tf.ln_f.weight)); W.add("t3.lnf_b", t(tf.ln_f.bias))
    W.add("t3.speech_emb", t(t3.speech_emb.weight))
    W.add("t3.head_w", t(t3.speech_head.weight))
    hb = t3.speech_head.bias if t3.speech_head.bias is not None else torch.zeros(t3.speech_head.weight.shape[0])
    W.add("t3.head_b", t(hb))
    W.add("t3.text_emb", t(t3.text_emb.weight))
    dummy = torch.tensor([[1, 2, 3]], dtype=torch.long)
    start = t3.hp.start_speech_token * torch.ones_like(dummy[:, :1])
    with torch.inference_mode():
        emb, len_cond = t3.prepare_input_embeds(t3_cond=m.conds.t3, text_tokens=dummy, speech_tokens=start, cfg_weight=0.0)
        # The per-request rows the C++ side rebuilds: text_emb[tok] then speech_emb[start] (input_pos_emb is None).
        rebuilt = torch.cat([t3.text_emb.weight[dummy[0]], t3.speech_emb.weight[start[0]]], 0)
        assert torch.equal(rebuilt, emb[0, len_cond:]), "per-request row rebuild differs from prepare_input_embeds"
    W.add("t3.prefix", t(emb[0, :len_cond]))
    meta["t3"] = {"n_layer": cfg.n_layer, "d_model": cfg.hidden_size, "n_head": cfg.n_head,
                  "d_ff": cfg.n_inner or 4 * cfg.hidden_size, "n_pos": tf.wpe.weight.shape[0],
                  "start_token": int(t3.hp.start_speech_token), "stop_token": int(t3.hp.stop_speech_token),
                  "n_speech_vocab": int(t3.speech_head.weight.shape[0]), "prefix_rows": int(len_cond),
                  "max_gen_len": 1000, "speech_oov": 6561}

    # ---------------- S3Gen flow ----------------
    from chatterbox.models.s3gen.const import S3GEN_SIL, S3GEN_SR
    s3 = m.s3gen
    fl = s3.flow
    gen = m.conds.gen
    W.add("flow.input_embedding", t(fl.input_embedding.weight))
    W.add("flow.prompt_token", gen["prompt_token"][0].to(torch.int32).numpy())
    W.add("flow.prompt_feat", t(gen["prompt_feat"][0]))  # [T1][80]
    with torch.inference_mode():
        e = torch.atleast_2d(gen["embedding"].float())
        e = torch.nn.functional.normalize(e, dim=1)
        spks = fl.spk_embed_affine_layer(e)[0]
    W.add("flow.spks", t(spks))
    W.add("flow.proj_w", t(fl.encoder_proj.weight)); W.add("flow.proj_b", t(fl.encoder_proj.bias))
    enc = fl.encoder
    assert enc.static_chunk_size == 0 and not enc.use_dynamic_chunk

    def lin(prefix, l):
        W.add(prefix + "_w", t(l.weight))
        if l.bias is not None:
            W.add(prefix + "_b", t(l.bias))

    def embed(prefix, emb_mod):
        lin(prefix + ".lin", emb_mod.out[0])
        W.add(prefix + ".ln_w", t(emb_mod.out[1].weight)); W.add(prefix + ".ln_b", t(emb_mod.out[1].bias))
        assert abs(emb_mod.out[1].eps - 1e-5) < 1e-12

    def layer(prefix, L):
        assert L.feed_forward_macaron is None and L.conv_module is None and L.normalize_before
        sa = L.self_attn
        assert sa.h == 8 and sa.d_k == 64
        W.add(prefix + ".nmha_w", t(L.norm_mha.weight)); W.add(prefix + ".nmha_b", t(L.norm_mha.bias))
        W.add(prefix + ".qkv_w", np.concatenate([t(sa.linear_q.weight), t(sa.linear_k.weight), t(sa.linear_v.weight)], 0))
        W.add(prefix + ".qkv_b", np.concatenate([t(sa.linear_q.bias), t(sa.linear_k.bias), t(sa.linear_v.bias)], 0))
        W.add(prefix + ".pos_w", t(sa.linear_pos.weight))
        W.add(prefix + ".pbu", t(sa.pos_bias_u)); W.add(prefix + ".pbv", t(sa.pos_bias_v))
        lin(prefix + ".out", sa.linear_out)
        W.add(prefix + ".nff_w", t(L.norm_ff.weight)); W.add(prefix + ".nff_b", t(L.norm_ff.bias))
        ff = L.feed_forward
        assert isinstance(ff.activation, torch.nn.SiLU), type(ff.activation)
        lin(prefix + ".w1", ff.w_1); lin(prefix + ".w2", ff.w_2)
        assert L.ff_scale == 1.0

    embed("enc.embed", enc.embed)
    pre = enc.pre_lookahead_layer
    assert pre.pre_lookahead_len == 3
    W.add("enc.pre.c1_w", conv_w(pre.conv1)); W.add("enc.pre.c1_b", t(pre.conv1.bias))
    W.add("enc.pre.c2_w", conv_w(pre.conv2)); W.add("enc.pre.c2_b", t(pre.conv2.bias))
    for i, L in enumerate(enc.encoders):
        layer(f"enc.e{i}", L)
    W.add("enc.up.conv_w", conv_w(enc.up_layer.conv)); W.add("enc.up.conv_b", t(enc.up_layer.conv.bias))
    assert enc.up_layer.stride == 2
    embed("enc.upembed", enc.up_embed)
    for i, L in enumerate(enc.up_encoders):
        layer(f"enc.u{i}", L)
    W.add("enc.after_w", t(enc.after_norm.weight)); W.add("enc.after_b", t(enc.after_norm.bias))
    # espnet rel-pos table (the module's own buffer; embed and up_embed share the same values)
    pe = enc.embed.pos_enc.pe[0]
    assert torch.equal(pe, enc.up_embed.pos_enc.pe[0]) and abs(enc.embed.pos_enc.xscale - 512 ** 0.5) < 1e-9
    W.add("enc.pe", t(pe))
    meta["flow"] = {"n_enc": len(enc.encoders), "n_up": len(enc.up_encoders), "vocab": int(fl.vocab_size),
                    "token_mel_ratio": int(fl.token_mel_ratio), "pre_lookahead": int(fl.pre_lookahead_len),
                    "sil_token": int(S3GEN_SIL), "sample_rate": int(S3GEN_SR), "n_cfm_steps": 2}

    # ---------------- meanflow estimator ----------------
    est = fl.decoder.estimator
    assert est.meanflow

    def resnet(prefix, rb):
        c1, c2 = rb.block1.block[0], rb.block2.block[0]
        W.add(prefix + ".c1_w", conv_w(c1)); W.add(prefix + ".c1_b", t(c1.bias))
        W.add(prefix + ".ln1_w", t(rb.block1.block[2].weight)); W.add(prefix + ".ln1_b", t(rb.block1.block[2].bias))
        W.add(prefix + ".c2_w", conv_w(c2)); W.add(prefix + ".c2_b", t(c2.bias))
        W.add(prefix + ".ln2_w", t(rb.block2.block[2].weight)); W.add(prefix + ".ln2_b", t(rb.block2.block[2].bias))
        W.add(prefix + ".res_w", t(rb.res_conv.weight)[:, :, 0]); W.add(prefix + ".res_b", t(rb.res_conv.bias))

    def tblock(prefix, tb):
        at = tb.attn1
        assert at.to_q.bias is None and at.heads == 8
        W.add(prefix + ".n1_w", t(tb.norm1.weight)); W.add(prefix + ".n1_b", t(tb.norm1.bias))
        W.add(prefix + ".qkv_w", np.concatenate([t(at.to_q.weight), t(at.to_k.weight), t(at.to_v.weight)], 0))
        W.add(prefix + ".out_w", t(at.to_out[0].weight)); W.add(prefix + ".out_b", t(at.to_out[0].bias))
        W.add(prefix + ".n3_w", t(tb.norm3.weight)); W.add(prefix + ".n3_b", t(tb.norm3.bias))
        W.add(prefix + ".ff1_w", t(tb.ff.net[0].proj.weight)); W.add(prefix + ".ff1_b", t(tb.ff.net[0].proj.bias))
        W.add(prefix + ".ff2_w", t(tb.ff.net[2].weight)); W.add(prefix + ".ff2_b", t(tb.ff.net[2].bias))

    (rb, tbs, ds), = est.down_blocks
    resnet("est.down.res", rb)
    for j, tb in enumerate(tbs):
        tblock(f"est.down.t{j}", tb)
    W.add("est.down.ds_w", conv_w(ds)); W.add("est.down.ds_b", t(ds.bias))
    for mi, (rbm, tbm) in enumerate(est.mid_blocks):
        resnet(f"est.mid{mi}.res", rbm)
        for j, tb in enumerate(tbm):
            tblock(f"est.mid{mi}.t{j}", tb)
    (rb, tbs, us), = est.up_blocks
    resnet("est.up.res", rb)
    for j, tb in enumerate(tbs):
        tblock(f"est.up.t{j}", tb)
    W.add("est.up.us_w", conv_w(us)); W.add("est.up.us_b", t(us.bias))
    fb = est.final_block.block
    W.add("est.final.c_w", conv_w(fb[0])); W.add("est.final.c_b", t(fb[0].bias))
    W.add("est.final.ln_w", t(fb[2].weight)); W.add("est.final.ln_b", t(fb[2].bias))
    W.add("est.proj_w", t(est.final_proj.weight)[:, :, 0]); W.add("est.proj_b", t(est.final_proj.bias))
    resnets = [est.down_blocks[0][0]] + [mb[0] for mb in est.mid_blocks] + [est.up_blocks[0][0]]
    tvs = []
    with torch.inference_mode():
        for (tt, rr) in [(0.0, 0.5), (0.5, 1.0)]:
            tt_ = torch.tensor([tt]); rr_ = torch.tensor([rr])
            a1 = est.time_mlp(est.time_embeddings(tt_).to(tt_.dtype))
            a2 = est.time_mlp(est.time_embeddings(rr_).to(tt_.dtype))
            temb = est.time_embed_mixer(torch.cat([a1, a2], dim=1))
            parts = [p.mlp(temb)[0] for p in resnets]  # mlp = Mish -> Linear: the reference's own op chain
            tvs.append(torch.cat(parts, 0))
    W.add("est.tv", t(torch.stack(tvs, 0)))
    meta["est"] = {"n_mid": len(est.mid_blocks), "n_t": len(tbs), "tv_sizes": [int(p.mlp[1].weight.shape[0]) for p in resnets],
                   "t_span": [0.0, 0.5, 1.0]}

    # ---------------- HiFT ----------------
    h = s3.mel2wav
    f0p = h.f0_predictor
    convs = [mod for mod in f0p.condnet if isinstance(mod, torch.nn.Conv1d)]
    for i, c in enumerate(convs):
        W.add(f"hift.f0.c{i}_w", conv_w(c)); W.add(f"hift.f0.c{i}_b", t(c.bias)); W.add(f"hift.f0.c{i}_g", conv_geom(c))
    W.add("hift.f0.cls_w", t(f0p.classifier.weight)); W.add("hift.f0.cls_b", t(f0p.classifier.bias))
    W.add("hift.src.lin_w", t(h.m_source.l_linear.weight)); W.add("hift.src.lin_b", t(h.m_source.l_linear.bias))

    def hconv(prefix, c):
        W.add(prefix + "_w", conv_w(c)); W.add(prefix + "_b", t(c.bias)); W.add(prefix + "_g", conv_geom(c))

    hconv("hift.pre", h.conv_pre)
    for i, u in enumerate(h.ups):
        Wt = t(u.weight)  # [Ci][Co][K]
        ci, co, k = Wt.shape
        W.add(f"hift.up{i}_w", np.ascontiguousarray(Wt.transpose(1, 2, 0).reshape(co * k, ci)))
        W.add(f"hift.up{i}_b", t(u.bias))
        W.add(f"hift.up{i}_g", np.array([k, ci, co, u.stride[0], u.padding[0], 1], np.int32))
    for i, c in enumerate(h.source_downs):
        hconv(f"hift.sd{i}", c)

    def hres(prefix, rb):
        for j, (c1, c2, a1, a2) in enumerate(zip(rb.convs1, rb.convs2, rb.activations1, rb.activations2)):
            assert not a1.alpha_logscale and not a2.alpha_logscale
            hconv(f"{prefix}.{j}.c1", c1); hconv(f"{prefix}.{j}.c2", c2)
            W.add(f"{prefix}.{j}.a1", t(a1.alpha)); W.add(f"{prefix}.{j}.i1", t(1.0 / (a1.alpha + a1.no_div_by_zero)))
            W.add(f"{prefix}.{j}.a2", t(a2.alpha)); W.add(f"{prefix}.{j}.i2", t(1.0 / (a2.alpha + a2.no_div_by_zero)))

    for i, rb in enumerate(h.source_resblocks):
        hres(f"hift.srb{i}", rb)
    for i, rb in enumerate(h.resblocks):
        hres(f"hift.rb{i}", rb)
    hconv("hift.post", h.conv_post)
    W.add("hift.stft_window", t(h.stft_window))
    W.add("s3.trim_fade", t(s3.trim_fade))
    sg = h.m_source.l_sin_gen
    meta["hift"] = {"n_ups": len(h.ups), "num_kernels": h.num_kernels, "lrelu_slope": h.lrelu_slope,
                    "audio_limit": h.audio_limit, "n_fft": h.istft_params["n_fft"], "hop": h.istft_params["hop_len"],
                    "f0_upsample": int(h.f0_upsamp.scale_factor), "harmonic_num": sg.harmonic_num,
                    "sine_amp": sg.sine_amp, "noise_std": sg.noise_std, "voiced_threshold": sg.voiced_threshold,
                    "sampling_rate": sg.sampling_rate, "n_res_per_block": len(h.resblocks[0].convs1),
                    "trim_fade": int(len(s3.trim_fade))}

    # ---------------- Perth ----------------
    wm = m.watermarker
    pn = wm.perth_net
    hp = pn.hp
    layers = list(pn.encoder.layers)
    for i, L in enumerate(layers):
        W.add(f"perth.c{i}_w", conv_w(L.conv)); W.add(f"perth.c{i}_b", t(L.conv.bias)); W.add(f"perth.c{i}_g", conv_geom(L.conv))
    meta["perth"] = {"sample_rate": hp.sample_rate, "n_fft": hp.n_fft, "hop": hp.hop_size, "win": hp.window_size,
                     "window": hp.window_fn, "mag_min": hp.stft_magnitude_min, "subband": pn.subband, "headroom_db": 15,
                     "acts": [bool(L.act) for L in layers], "mask_p": 0.05, "leaky_slope": 0.01,
                     "resample": "soxr HQ (librosa.resample res_type soxr_hq, fix=True)"}

    # ---------------- tokenizer + unicode tables ----------------
    tok = m.tokenizer
    vocab = tok.get_vocab()
    n_base = max(i for s, i in vocab.items() if i < 50257) + 1
    strs = [None] * n_base
    for s, i in vocab.items():
        if i < n_base:
            strs[i] = s
    assert all(s is not None for s in strs)
    blob = bytearray(); off = [0]
    for s in strs:
        blob += s.encode("utf-8"); off.append(len(blob))
    W.add("tok.vocab_blob", np.frombuffer(bytes(blob), np.uint8)); W.add("tok.vocab_off", np.array(off, np.int32))
    merges_path = a.assets / "merges.txt"
    lines = [ln for ln in merges_path.read_text(encoding="utf-8").split("\n") if ln and not ln.startswith("#version")]
    W.add("tok.merges_blob", np.frombuffer("\n".join(lines).encode("utf-8"), np.uint8))
    added = json.loads((a.assets / "added_tokens.json").read_text())
    ab = bytearray(); aoff = [0]; aids = []
    for s, i in sorted(added.items(), key=lambda kv: kv[1]):
        ab += s.encode("utf-8"); aoff.append(len(ab)); aids.append(i)
    W.add("tok.added_blob", np.frombuffer(bytes(ab), np.uint8)); W.add("tok.added_off", np.array(aoff, np.int32))
    W.add("tok.added_ids", np.array(aids, np.int32))
    cat = np.zeros(0x110000, np.uint8)
    up = []
    for cp in range(0x110000):
        ch = chr(cp)
        f = 0
        c = unicodedata.category(ch)
        if c.startswith("L"): f |= 1
        if c.startswith("N"): f |= 2
        if ch.isspace(): f |= 4
        if ch.islower():
            f |= 8
            u = ch.upper()
            if len(u) == 1 and u != ch:
                up.append((cp, ord(u)))
        cat[cp] = f
    W.add("uni.cat", cat); W.add("uni.upper", np.array(up, np.int32).reshape(-1, 2))
    meta["tok"] = {"model_max_length": int(tok.model_max_length), "n_base": n_base, "eos": 50256,
                   "unicode": unicodedata.unidata_version}
    import importlib.metadata as im
    asset_manifest = a.assets / "asset-manifest.json"
    if not asset_manifest.is_file():
        asset_manifest = a.assets / "sources.json"
    meta["provenance"] = {"chatterbox_tts": im.version("chatterbox-tts"), "torch": torch.__version__,
                          "resemble_perth": im.version("resemble-perth"),
                          "assets_manifest_sha256": hashlib.sha256(asset_manifest.read_bytes()).hexdigest()}
    sha = W.write(a.out, meta)
    Path(str(a.out) + ".sha256").write_text(sha + "\n")
    nbytes = sum(x.nbytes for x in W.t.values())
    print(json.dumps({"pack": str(a.out), "sha256": sha, "tensors": len(W.t), "bytes": nbytes,
                      "seconds": round(time.time() - t0, 1)}))


if __name__ == "__main__":
    main()
