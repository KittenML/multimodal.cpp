"""Build the Chatterbox Turbo weight pack (turbo.vcpack) for the Multimodal.cpp HIP plugin.

Offline asset preparation, run once per asset set on a host with the pinned reference environment (never in the
serving path). It loads the pinned reference (chatterbox-tts 0.1.7 ChatterboxTurboTTS.from_local + Perth) and
writes every tensor the native engine needs as FP32 (int32 for token ids, raw bytes for the tokenizer), plus
values the reference computes the same way for every request and that the engine therefore stores instead of
recomputing:
  * t3.prefix      T3 voice-conditioning embeddings (speaker projection + prompt speech tokens), [P][1024]
  * flow.spks      spk_embed_affine_layer(normalize(x-vector)), [80]
  * est.tv{0,1}    each CausalResnetBlock1D's time projection mlp(t_emb) for meanflow step 0 (t=0, r=0.5) and
                   step 1 (t=0.5, r=1): the time embedding depends only on (t, r), which are fixed for the 2-step
                   meanflow schedule (linspace(0, 1, 3))
  * enc.pe         EspnetRelPositionalEncoding table (max_len 5000), [9999][512]
  * hift weights   weight-norm folded (module.weight as the reference's parametrisation computes it)
These are computed on the same device as the reference (cuda/ROCm) in FP32.

Binary format (little endian): b"VCTPACK1", u32 count, then per tensor: u16 name_len, name, u8 dtype (0 f32,
1 i32, 2 u8), u8 ndim, i64 dims[ndim], u64 offset (absolute, 256-aligned), u64 nbytes. Data follows.

usage: python make_pack.py --assets assets/turbo --out assets/turbo/turbo.vcpack
"""
from __future__ import annotations

import argparse
import hashlib
import json
import struct
from pathlib import Path

import numpy as np
import torch

D = 1024
VS, VS_PAD = 6563, 6592


class Pack:
    def __init__(self):
        self.items = []  # (name, np.ndarray)

    def add(self, name, t, dtype=np.float32):
        if torch.is_tensor(t):
            t = t.detach().to("cpu")
            t = t.float() if dtype == np.float32 else t
            t = t.numpy()
        a = np.ascontiguousarray(np.asarray(t, dtype=dtype))
        assert name not in {n for n, _ in self.items}, name
        self.items.append((name, a))

    def add_bytes(self, name, b: bytes):
        self.items.append((name, np.frombuffer(b, dtype=np.uint8).copy()))

    def write(self, path: Path):
        code = {np.dtype(np.float32): 0, np.dtype(np.int32): 1, np.dtype(np.uint8): 2}
        hdr = bytearray(b"VCTPACK1")
        hdr += struct.pack("<I", len(self.items))
        # header size first (offsets depend on it)
        def entry(name, a, off):
            nb = name.encode()
            e = struct.pack("<H", len(nb)) + nb + struct.pack("<BB", code[a.dtype], a.ndim)
            e += b"".join(struct.pack("<q", int(d)) for d in a.shape)
            e += struct.pack("<QQ", off, a.nbytes)
            return e
        size = len(hdr) + sum(len(entry(n, a, 0)) for n, a in self.items)
        off = (size + 4095) // 4096 * 4096
        offs = []
        for n, a in self.items:
            offs.append(off)
            off = (off + a.nbytes + 255) // 256 * 256
        for (n, a), o in zip(self.items, offs):
            hdr += entry(n, a, o)
        with open(path, "wb") as f:
            f.write(hdr)
            for (n, a), o in zip(self.items, offs):
                f.seek(o)
                f.write(a.tobytes())
            f.truncate(off)
        return off


def _js(o):
    return o.item() if hasattr(o, "item") else (list(o) if isinstance(o, tuple) else str(o))


def conv_w(conv):
    """torch Conv1d weight [Co][Ci][K] -> [Co][K][Ci] (the im2col order: k outer, ci inner)."""
    return conv.weight.detach().permute(0, 2, 1).contiguous()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--assets", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args()
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    from chatterbox.tts_turbo import ChatterboxTurboTTS
    import chatterbox.tts_turbo as tts_turbo_mod
    import perth
    m = ChatterboxTurboTTS.from_local(a.assets, device=a.device)
    P = Pack()
    meta = {"model": "chatterbox-turbo", "format": 1, "sample_rate": int(m.sr)}

    # ---------------- T3 (GPT-2 medium) ----------------
    t3 = m.t3
    tf = t3.tfmr
    P.add("t3.wpe", tf.wpe.weight)
    P.add("t3.text_emb", t3.text_emb.weight)
    P.add("t3.speech_emb", t3.speech_emb.weight)
    P.add("t3.ln_f.w", tf.ln_f.weight)
    P.add("t3.ln_f.b", tf.ln_f.bias)
    W = t3.speech_head.weight.detach()
    head_t = torch.zeros(D, VS_PAD, dtype=torch.float32, device=W.device)
    head_t[:, :VS] = W.t()
    head_b = torch.zeros(VS_PAD, dtype=torch.float32, device=W.device)
    head_b[:VS] = t3.speech_head.bias.detach()
    P.add("t3.head_t", head_t)
    P.add("t3.head_b", head_b)
    assert len(tf.h) == 24
    for l, blk in enumerate(tf.h):
        p = f"t3.h{l}."
        P.add(p + "ln1_w", blk.ln_1.weight); P.add(p + "ln1_b", blk.ln_1.bias)
        P.add(p + "attn_w", blk.attn.c_attn.weight); P.add(p + "attn_b", blk.attn.c_attn.bias)
        P.add(p + "proj_w", blk.attn.c_proj.weight); P.add(p + "proj_b", blk.attn.c_proj.bias)
        P.add(p + "ln2_w", blk.ln_2.weight); P.add(p + "ln2_b", blk.ln_2.bias)
        P.add(p + "fc_w", blk.mlp.c_fc.weight); P.add(p + "fc_b", blk.mlp.c_fc.bias)
        P.add(p + "fcp_w", blk.mlp.c_proj.weight); P.add(p + "fcp_b", blk.mlp.c_proj.bias)
    with torch.inference_mode():
        cond = t3.prepare_conditioning(m.conds.t3)[0].float()
    P.add("t3.prefix", cond)
    meta["t3_prefix_len"] = int(cond.shape[0])

    # ---------------- S3Gen flow ----------------
    s3 = m.s3gen
    fl = s3.flow
    gen = m.conds.gen
    P.add("flow.input_embedding", fl.input_embedding.weight)
    pt = gen["prompt_token"].detach().reshape(-1).to("cpu").to(torch.int64)
    P.add("flow.prompt_token", pt.numpy().astype(np.int32), np.int32)
    pf = gen["prompt_feat"].detach().float()
    assert pf.dim() == 3 and pf.shape[0] == 1 and pf.shape[2] == 80, pf.shape
    P.add("flow.prompt_feat", pf[0])  # [Tp_mel][80] (time-major, as the reference keeps it)
    with torch.inference_mode():
        emb = torch.atleast_2d(gen["embedding"].to(a.device).float())
        emb = torch.nn.functional.normalize(emb, dim=1)
        spks = fl.spk_embed_affine_layer(emb)[0]
    P.add("flow.spks", spks)
    P.add("flow.encoder_proj.w", fl.encoder_proj.weight)
    P.add("flow.encoder_proj.b", fl.encoder_proj.bias)
    meta["prompt_tokens"] = int(pt.numel())
    meta["prompt_mel"] = int(pf.shape[1])

    enc = fl.encoder
    P.add("enc.embed.lin.w", enc.embed.out[0].weight); P.add("enc.embed.lin.b", enc.embed.out[0].bias)
    P.add("enc.embed.ln.w", enc.embed.out[1].weight); P.add("enc.embed.ln.b", enc.embed.out[1].bias)
    assert abs(enc.embed.out[1].eps - 1e-5) < 1e-12
    pe = enc.embed.pos_enc
    pe.extend_pe(torch.zeros(1, 5000, device=a.device))
    P.add("enc.pe", pe.pe[0].float())  # [2*5000-1][512]; centre index 4999 = relative position 0
    P.add("enc.pre.c1.w", conv_w(enc.pre_lookahead_layer.conv1)); P.add("enc.pre.c1.b", enc.pre_lookahead_layer.conv1.bias)
    P.add("enc.pre.c2.w", conv_w(enc.pre_lookahead_layer.conv2)); P.add("enc.pre.c2.b", enc.pre_lookahead_layer.conv2.bias)
    assert enc.pre_lookahead_layer.pre_lookahead_len == 3

    def conformer(prefix, layer):
        at = layer.self_attn
        assert layer.feed_forward_macaron is None and layer.conv_module is None and layer.normalize_before
        assert abs(layer.norm_mha.eps - 1e-12) < 1e-15 and abs(layer.norm_ff.eps - 1e-12) < 1e-15
        P.add(prefix + "nm.w", layer.norm_mha.weight); P.add(prefix + "nm.b", layer.norm_mha.bias)
        Wqkv = torch.cat([at.linear_q.weight, at.linear_k.weight, at.linear_v.weight], 0)
        bqkv = torch.cat([at.linear_q.bias, at.linear_k.bias, at.linear_v.bias], 0)
        P.add(prefix + "qkv.w", Wqkv); P.add(prefix + "qkv.b", bqkv)
        P.add(prefix + "out.w", at.linear_out.weight); P.add(prefix + "out.b", at.linear_out.bias)
        P.add(prefix + "pos.w", at.linear_pos.weight)
        P.add(prefix + "pbu", at.pos_bias_u); P.add(prefix + "pbv", at.pos_bias_v)
        P.add(prefix + "nf.w", layer.norm_ff.weight); P.add(prefix + "nf.b", layer.norm_ff.bias)
        ff = layer.feed_forward
        P.add(prefix + "w1.w", ff.w_1.weight); P.add(prefix + "w1.b", ff.w_1.bias)
        P.add(prefix + "w2.w", ff.w_2.weight); P.add(prefix + "w2.b", ff.w_2.bias)
        assert isinstance(ff.activation, torch.nn.SiLU), type(ff.activation)

    assert len(enc.encoders) == 6 and len(enc.up_encoders) == 4
    for i, layer in enumerate(enc.encoders):
        conformer(f"enc.L{i}.", layer)
    P.add("enc.up.w", conv_w(enc.up_layer.conv)); P.add("enc.up.b", enc.up_layer.conv.bias)
    assert enc.up_layer.stride == 2
    P.add("enc.up_embed.lin.w", enc.up_embed.out[0].weight); P.add("enc.up_embed.lin.b", enc.up_embed.out[0].bias)
    P.add("enc.up_embed.ln.w", enc.up_embed.out[1].weight); P.add("enc.up_embed.ln.b", enc.up_embed.out[1].bias)
    for i, layer in enumerate(enc.up_encoders):
        conformer(f"enc.U{i}.", layer)
    P.add("enc.after_norm.w", enc.after_norm.weight); P.add("enc.after_norm.b", enc.after_norm.bias)
    assert abs(enc.after_norm.eps - 1e-5) < 1e-12

    # ---------------- meanflow estimator ----------------
    est = fl.decoder.estimator
    assert est.meanflow and est.static_chunk_size == 0
    resnets = []

    def resnet(prefix, rb):
        c1, ln1 = rb.block1.block[0], rb.block1.block[2]
        c2, ln2 = rb.block2.block[0], rb.block2.block[2]
        assert c1.kernel_size[0] == 3 and c1.causal_padding == (2, 0)
        P.add(prefix + "c1.w", conv_w(c1)); P.add(prefix + "c1.b", c1.bias)
        P.add(prefix + "ln1.w", ln1.weight); P.add(prefix + "ln1.b", ln1.bias)
        P.add(prefix + "c2.w", conv_w(c2)); P.add(prefix + "c2.b", c2.bias)
        P.add(prefix + "ln2.w", ln2.weight); P.add(prefix + "ln2.b", ln2.bias)
        P.add(prefix + "res.w", rb.res_conv.weight[:, :, 0]); P.add(prefix + "res.b", rb.res_conv.bias)
        resnets.append(rb)

    def tblock(prefix, tb):
        at = tb.attn1
        assert at.to_q.bias is None and at.heads == 8 and tb.attn2 is None
        P.add(prefix + "n1.w", tb.norm1.weight); P.add(prefix + "n1.b", tb.norm1.bias)
        P.add(prefix + "qkv.w", torch.cat([at.to_q.weight, at.to_k.weight, at.to_v.weight], 0))
        P.add(prefix + "out.w", at.to_out[0].weight); P.add(prefix + "out.b", at.to_out[0].bias)
        P.add(prefix + "n3.w", tb.norm3.weight); P.add(prefix + "n3.b", tb.norm3.bias)
        P.add(prefix + "ff1.w", tb.ff.net[0].proj.weight); P.add(prefix + "ff1.b", tb.ff.net[0].proj.bias)
        P.add(prefix + "ff2.w", tb.ff.net[2].weight); P.add(prefix + "ff2.b", tb.ff.net[2].bias)
        assert tb.ff.net[0].approximate == "none"

    def conv3(prefix, c):
        assert c.kernel_size[0] == 3 and c.stride[0] == 1 and getattr(c, "causal_padding", None) == (2, 0)
        P.add(prefix + "w", conv_w(c)); P.add(prefix + "b", c.bias)

    (rb, tbs, ds), = est.down_blocks
    resnet("est.down.rn.", rb)
    for j, tb in enumerate(tbs):
        tblock(f"est.down.tb{j}.", tb)
    conv3("est.down.ds.", ds)
    assert len(est.mid_blocks) == 12
    for i, (rb, tbs) in enumerate(est.mid_blocks):
        resnet(f"est.mid{i}.rn.", rb)
        for j, tb in enumerate(tbs):
            tblock(f"est.mid{i}.tb{j}.", tb)
    (rb, tbs, us), = est.up_blocks
    resnet("est.up.rn.", rb)
    for j, tb in enumerate(tbs):
        tblock(f"est.up.tb{j}.", tb)
    conv3("est.up.us.", us)
    fb = est.final_block.block
    conv3("est.final.c.", fb[0])
    P.add("est.final.ln.w", fb[2].weight); P.add("est.final.ln.b", fb[2].bias)
    P.add("est.proj.w", est.final_proj.weight[:, :, 0]); P.add("est.proj.b", est.final_proj.bias)
    # time projections for the two meanflow steps (exactly the reference's ops, on the reference device)
    t_span = torch.linspace(0, 1, 3, device=a.device, dtype=torch.float32)
    with torch.inference_mode():
        for s in range(2):
            t, r = t_span[s][None], t_span[s + 1][None]
            tt = est.time_mlp(est.time_embeddings(t).to(t.dtype))
            rr = est.time_mlp(est.time_embeddings(r).to(t.dtype))
            temb = est.time_embed_mixer(torch.cat([tt, rr], dim=1))
            tv = torch.cat([rb.mlp(temb)[0] for rb in resnets], 0)
            P.add(f"est.tv{s}", tv)
            meta[f"meanflow_dt{s}"] = float(r - t)
    meta["est_resnets"] = len(resnets)

    # ---------------- HiFT vocoder ----------------
    h = s3.mel2wav
    f0p = h.f0_predictor
    k = 0
    for mod in f0p.condnet:
        if isinstance(mod, torch.nn.Conv1d):
            P.add(f"hift.f0.c{k}.w", conv_w(mod)); P.add(f"hift.f0.c{k}.b", mod.bias)
            k += 1
    assert k == 5
    P.add("hift.f0.cls.w", f0p.classifier.weight); P.add("hift.f0.cls.b", f0p.classifier.bias)
    ms = h.m_source
    P.add("hift.src.lin.w", ms.l_linear.weight); P.add("hift.src.lin.b", ms.l_linear.bias)
    sg = ms.l_sin_gen
    meta["hift"] = {"sine_amp": sg.sine_amp, "noise_std": sg.noise_std, "harmonic_num": sg.harmonic_num,
                    "sampling_rate": sg.sampling_rate, "voiced_threshold": sg.voiced_threshold,
                    "upsample_rates": [8, 5, 3], "n_fft": h.istft_params["n_fft"], "hop": h.istft_params["hop_len"],
                    "lrelu_slope": h.lrelu_slope, "audio_limit": h.audio_limit}
    P.add("hift.conv_pre.w", conv_w(h.conv_pre)); P.add("hift.conv_pre.b", h.conv_pre.bias)
    for i, u in enumerate(h.ups):
        P.add(f"hift.ups{i}.w", u.weight)  # ConvTranspose1d [Cin][Cout][K]
        P.add(f"hift.ups{i}.b", u.bias)
        meta[f"hift_ups{i}"] = [u.in_channels, u.out_channels, u.kernel_size[0], u.stride[0], u.padding[0]]
    for i, sd in enumerate(h.source_downs):
        P.add(f"hift.sd{i}.w", conv_w(sd)); P.add(f"hift.sd{i}.b", sd.bias)
        meta[f"hift_sd{i}"] = [sd.in_channels, sd.out_channels, sd.kernel_size[0], sd.stride[0], sd.padding[0]]

    def resblock(prefix, rbk):
        for d in range(3):
            c1, c2 = rbk.convs1[d], rbk.convs2[d]
            P.add(f"{prefix}d{d}.c1.w", conv_w(c1)); P.add(f"{prefix}d{d}.c1.b", c1.bias)
            P.add(f"{prefix}d{d}.c2.w", conv_w(c2)); P.add(f"{prefix}d{d}.c2.b", c2.bias)
            assert not rbk.activations1[d].alpha_logscale
            P.add(f"{prefix}d{d}.a1", rbk.activations1[d].alpha)
            P.add(f"{prefix}d{d}.a2", rbk.activations2[d].alpha)
        meta[prefix + "geom"] = [rbk.convs1[0].in_channels, rbk.convs1[0].kernel_size[0],
                                 [c.dilation[0] for c in rbk.convs1]]

    for i, rbk in enumerate(h.source_resblocks):
        resblock(f"hift.srb{i}.", rbk)
    for j, rbk in enumerate(h.resblocks):
        resblock(f"hift.rb{j}.", rbk)
    P.add("hift.conv_post.w", conv_w(h.conv_post)); P.add("hift.conv_post.b", h.conv_post.bias)
    P.add("hift.window", h.stft_window)
    n_trim = 24000 // 50
    P.add("s3.trim_fade", s3.trim_fade)
    assert s3.trim_fade.numel() == 2 * n_trim

    # ---------------- Perth implicit watermarker ----------------
    wm = m.watermarker
    pn = wm.perth_net
    convs = [l.conv for l in pn.encoder.layers]
    for i, c in enumerate(convs):
        P.add(f"perth.c{i}.w", conv_w(c)); P.add(f"perth.c{i}.b", c.bias)
    hp = pn.hp
    meta["perth"] = {"sample_rate": hp.sample_rate, "n_fft": hp.n_fft, "hop": hp.hop_size, "win": hp.window_size,
                     "subband": pn.subband, "mag_min": hp.stft_magnitude_min, "layers": len(convs),
                     "act": [bool(l.act) for l in pn.encoder.layers]}
    P.add("perth.window", torch.hann_window(hp.window_size))

    # ---------------- tokenizer ----------------
    tok = m.tokenizer
    vocab = tok.get_vocab()  # str -> id (base + added)
    n = max(vocab.values()) + 1
    inv = [""] * n
    for s, i in vocab.items():
        inv[i] = s
    assert all("\n" not in s for s in inv)
    P.add_bytes("tok.vocab", "\n".join(inv).encode("utf-8"))
    # merges in rank order from the backing tokenizer.json model
    tj = json.loads(tok.backend_tokenizer.to_str())
    merges = tj["model"]["merges"]
    merges = [" ".join(mm) if isinstance(mm, list) else mm for mm in merges]
    P.add_bytes("tok.merges", "\n".join(merges).encode("utf-8"))
    added = [(t["id"], t["content"]) for t in tj.get("added_tokens", [])]
    P.add_bytes("tok.added", "\n".join(f"{i}\t{c}" for i, c in added).encode("utf-8"))
    meta["tokenizer"] = {"n_vocab": n, "n_merges": len(merges), "n_added": len(added),
                         "pre_tokenizer": json.dumps(tj.get("pre_tokenizer"))[:400],
                         "normalizer": json.dumps(tj.get("normalizer"))[:200]}
    import inspect
    meta["punc_norm_source_sha256"] = hashlib.sha256(inspect.getsource(tts_turbo_mod.punc_norm).encode()).hexdigest()
    meta["perth_version"] = getattr(perth, "__version__", "unknown")
    P.add_bytes("meta.json", json.dumps(meta, sort_keys=True, default=_js).encode())
    size = P.write(a.out)
    h256 = hashlib.sha256(a.out.read_bytes()).hexdigest()
    print(json.dumps({"out": str(a.out), "bytes": size, "tensors": len(P.items), "sha256": h256, "meta": meta},
                     indent=1, default=_js)[:4000])


if __name__ == "__main__":
    main()
