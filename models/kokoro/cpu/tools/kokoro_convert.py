#!/usr/bin/env python3
"""Convert hexgrad/Kokoro-82M (kokoro-v1_0.pth) into the tts08 engine format.

Outputs (in --out):
  kokoro_fp32_arch.json   graph for the tts08 graph executor (Kokoro shapes)
  kokoro_fp32.bin         W1X1 weight file (fp32, weight_norm folded exactly as torch does)
  voices/<voice>.bin      raw float32 voice packs [510, 256]

Kokoro and KittenTTS 80M share the StyleTTS2 + iSTFTNet graph (KittenTTS is distilled from Kokoro). Kokoro
differences handled here: 3 generator resblocks per stage with kernels 3/7/11, torch.stft reflect padding,
torch.istft window-envelope normalisation, the SineGen random initial phase + noise (torch CPU RNG stream),
round-half-to-even durations (torch.round), no 5000-sample tail trim.
Derived from cpp-nn-inference tools/kitten/{gen_arch_kitten,extract_weights_kitten}.py (KittenML).
"""
import argparse, io, json, math, os, struct, hashlib
import numpy as np

N_TOKEN, BERT_EMBED, BERT_HIDDEN, BERT_FF, BERT_HEADS, BERT_LAYERS = 178, 128, 768, 2048, 12, 12
STYLE_DIM, MAX_DUR, TE_KERN = 128, 50, 5
HIDDEN_DIM, N_LAYER, ENC_CH, DEC_HIDDEN, UPS_INIT_CH = 512, 3, 1024, 1024, 512
UPS_RATES, UPS_KERNELS = [10, 6], [20, 12]
RB_KERNELS, RB_DILATIONS = [3, 7, 11], [[1, 3, 5], [1, 3, 5], [1, 3, 5]]
NOISE_KERNELS = [7, 11]
NFFT, HOP, HARMONIC_NUM = 20, 5, 8
DEC_CTX = 66


def nd(name, op, inputs, outputs, **kw):
    n = {"name": name, "op": op, "inputs": inputs if isinstance(inputs, list) else [inputs],
         "outputs": outputs if isinstance(outputs, list) else [outputs]}
    n.update(kw)
    return n


def ada_in1d(name, inp, style, out, C):
    return nd(name, "ada_in1d_fp32", [inp, style], [out], C=C, C_style=STYLE_DIM)


def adain_resblk1d(pfx, dim_in, dim_out, style, upsample, x_in):
    n = [ada_in1d(f"{pfx}_n1", x_in, style, f"{pfx}_n1t", dim_in),
         nd(f"{pfx}_r1", "leaky_relu_fp32", [f"{pfx}_n1t"], [f"{pfx}_r1t"], alpha=0.2)]
    c1_in = f"{pfx}_r1t"
    if upsample:
        n.append(nd(f"{pfx}_pool", "conv_transpose1d_fp32", [f"{pfx}_r1t"], [f"{pfx}_pooled"], C_in=dim_in,
                    C_out=dim_in, kernel_size=3, stride=2, padding=1, output_padding=1, groups=dim_in))
        c1_in = f"{pfx}_pooled"
    n += [nd(f"{pfx}_c1", "conv1d_fp32", [c1_in], [f"{pfx}_c1t"], C_in=dim_in, C_out=dim_out, kernel_size=3,
             stride=1, padding=1),
          ada_in1d(f"{pfx}_n2", f"{pfx}_c1t", style, f"{pfx}_n2t", dim_out),
          nd(f"{pfx}_r2", "leaky_relu_fp32", [f"{pfx}_n2t"], [f"{pfx}_r2t"], alpha=0.2),
          nd(f"{pfx}_c2", "conv1d_fp32", [f"{pfx}_r2t"], [f"{pfx}_c2t"], C_in=dim_out, C_out=dim_out,
             kernel_size=3, stride=1, padding=1)]
    sc = x_in
    if upsample:
        n.append(nd(f"{pfx}_sc_up", "upsample_nearest1d_fp32", [x_in], [f"{pfx}_sc_up_t"], scale_factor=2))
        sc = f"{pfx}_sc_up_t"
    if dim_in != dim_out:
        n.append(nd(f"{pfx}_sc", "conv1d_fp32", [sc], [f"{pfx}_sc_t"], C_in=dim_in, C_out=dim_out,
                    kernel_size=1, stride=1, padding=0))
        sc = f"{pfx}_sc_t"
    n += [nd(f"{pfx}_add", "add_fp32", [f"{pfx}_c2t", sc], [f"{pfx}_addt"]),
          nd(f"{pfx}_sc2", "scale_fp32", [f"{pfx}_addt"], [f"{pfx}_out"], scalar=1.0 / math.sqrt(2))]
    return n, f"{pfx}_out"


WINO_PHASE = False  # set by --wino-phase: dilated generator convs run as Winograd phase convs (algorithm row)


def adain_resblk1_gen(pfx, ch, kernel, dilations, style, x_in):
    n, cur = [], x_in
    for di, dil in enumerate(dilations):
        ip = f"{pfx}_d{di}"
        n += [ada_in1d(f"{ip}_n1", cur, style, f"{ip}_n1t", ch),
              nd(f"{ip}_sk1", "snake1d_fp32", [f"{ip}_n1t"], [f"{ip}_sk1t"]),
              nd(f"{ip}_c1", "conv1d_fp32", [f"{ip}_sk1t"], [f"{ip}_c1t"], C_in=ch, C_out=ch, kernel_size=kernel,
                 stride=1, padding=(kernel * dil - dil) // 2, dilation=dil, **({"wino_phase": True} if WINO_PHASE and dil > 1 else {})),
              ada_in1d(f"{ip}_n2", f"{ip}_c1t", style, f"{ip}_n2t", ch),
              nd(f"{ip}_sk2", "snake1d_fp32", [f"{ip}_n2t"], [f"{ip}_sk2t"]),
              nd(f"{ip}_c2", "conv1d_fp32", [f"{ip}_sk2t"], [f"{ip}_c2t"], C_in=ch, C_out=ch, kernel_size=kernel,
                 stride=1, padding=(kernel - 1) // 2, dilation=1),
              nd(f"{ip}_add", "add_fp32", [f"{ip}_c2t", cur], [f"{ip}_out"])]
        cur = f"{ip}_out"
    return n, cur


def build_arch(rng_mode="torch_cpu"):
    nodes = [nd("bert_embed", "bert_embeddings_fp32", ["phoneme_ids"], ["t_emb"], emb_size=BERT_EMBED),
             nd("bert_enc_proj", "seqgemm_fp32", ["t_emb"], ["t_emb_proj"], C_in=BERT_EMBED, C_out=BERT_HIDDEN)]
    cur = "t_emb_proj"
    for li in range(BERT_LAYERS):  # ALBERT: one shared layer applied 12 times (shared weight names)
        nodes += [nd("bert_attn", "attention_fp32", [cur], [f"bl{li}_attn"], embed_dim=BERT_HIDDEN, num_heads=BERT_HEADS),
                  nd(f"bl{li}_add1n", "add_fp32", [cur, f"bl{li}_attn"], [f"bl{li}_add1"]),
                  nd("bert_attn_ln", "layernorm_fp32", [f"bl{li}_add1"], [f"bl{li}_aln"], eps=1e-12),
                  nd("bert_ff1", "seqgemm_fp32", [f"bl{li}_aln"], [f"bl{li}_ff1"], C_in=BERT_HIDDEN, C_out=BERT_FF, gelu=True),
                  nd("bert_ff2", "seqgemm_fp32", [f"bl{li}_ff1"], [f"bl{li}_ff2"], C_in=BERT_FF, C_out=BERT_HIDDEN),
                  nd(f"bl{li}_add2n", "add_fp32", [f"bl{li}_aln", f"bl{li}_ff2"], [f"bl{li}_add2"]),
                  nd("bert_full_ln", "layernorm_fp32", [f"bl{li}_add2"], [f"bl{li}_fln"], eps=1e-12)]
        cur = f"bl{li}_fln"
    nodes.append(nd("bert_enc", "seqgemm_fp32", [cur], ["t_bert_enc"], C_in=BERT_HIDDEN, C_out=HIDDEN_DIM))
    # Text encoder
    nodes.append(nd("te_embed", "embedding_fp32", ["phoneme_ids"], ["t_te_emb"], num_embeddings=N_TOKEN,
                    embedding_dim=HIDDEN_DIM))
    te = "t_te_emb"
    for ci in range(N_LAYER):
        nodes += [nd(f"te_conv_{ci}", "conv1d_fp32", [te], [f"t_te_c{ci}"], C_in=HIDDEN_DIM, C_out=HIDDEN_DIM,
                     kernel_size=TE_KERN, stride=1, padding=(TE_KERN - 1) // 2),
                  nd(f"te_ln_{ci}", "layernorm_fp32", [f"t_te_c{ci}"], [f"t_te_l{ci}"], eps=1e-5),
                  nd(f"te_relu_{ci}", "leaky_relu_fp32", [f"t_te_l{ci}"], [f"t_te_a{ci}"], alpha=0.2)]
        te = f"t_te_a{ci}"
    nodes.append(nd("te_lstm", "lstm_fp32", [te], ["t_te"], hidden_size=HIDDEN_DIM // 2, bidirectional=True))
    # Duration encoder
    nodes.append(nd("de_cat_init", "concat1d_fp32", ["t_bert_enc", "style_pred"], ["t_de_c0"], C2=STYLE_DIM))
    de = "t_de_c0"
    for li in range(N_LAYER):
        nodes += [nd(f"de_lstm_{li}", "lstm_fp32", [de], [f"t_de_lstm{li}"], hidden_size=HIDDEN_DIM // 2, bidirectional=True),
                  nd(f"de_adaln_{li}", "ada_layer_norm_fp32", [f"t_de_lstm{li}", "style_pred"], [f"t_de_aln{li}"],
                     C=HIDDEN_DIM, C_style=STYLE_DIM),
                  nd(f"de_cat_{li}", "concat1d_fp32", [f"t_de_aln{li}", "style_pred"], [f"t_de_cat{li}"], C2=STYLE_DIM)]
        de = f"t_de_cat{li}"
    nodes += [nd("pred_lstm", "lstm_fp32", [de], ["t_pred_lstm"], hidden_size=HIDDEN_DIM // 2, bidirectional=True),
              nd("dur_proj", "seqgemm_fp32", ["t_pred_lstm"], ["t_dur_raw"], C_in=HIDDEN_DIM, C_out=MAX_DUR),
              nd("dur_sig", "sigmoid_fp32", ["t_dur_raw"], ["t_dur_sig"]),
              nd("dur_sum", "sum_channels_fp32", ["t_dur_sig"], ["t_dur"]),
              # torch.round is round-half-to-even
              nd("len_reg_en", "length_regulate_fp32", [de, "t_dur"], ["en"], round_half_even=True),
              nd("len_reg_asr", "length_regulate_fp32", ["t_te", "t_dur"], ["asr"], round_half_even=True),
              nd("shared_lstm", "lstm_fp32", ["en"], ["t_shared"], hidden_size=HIDDEN_DIM // 2, bidirectional=True)]
    H = HIDDEN_DIM
    for br, proj, out in (("f0b", "f0_proj", "t_f0"), ("nb", "n_proj", "t_n")):
        c = "t_shared"
        for bi, (din, dout, ups) in enumerate([(H, H, False), (H, H // 2, True), (H // 2, H // 2, False)]):
            b, c = adain_resblk1d(f"{br}{bi}", din, dout, "style_pred", ups, c)
            nodes += b
        nodes.append(nd(proj, "conv1d_fp32", [c], [out], C_in=H // 2, C_out=1, kernel_size=1, stride=1, padding=0))
    # Decoder
    nodes += [nd("dec_f0_conv", "conv1d_fp32", ["t_f0"], ["t_f0d"], C_in=1, C_out=1, kernel_size=3, stride=2, padding=1),
              nd("dec_n_conv", "conv1d_fp32", ["t_n"], ["t_nd"], C_in=1, C_out=1, kernel_size=3, stride=2, padding=1),
              nd("dec_cat_01", "concat1d_fp32", ["asr", "t_f0d"], ["t_dec_cat01"], C2=1),
              nd("dec_cat_012", "concat1d_fp32", ["t_dec_cat01", "t_nd"], ["t_dec_in"], C2=1),
              nd("asr_res", "conv1d_fp32", ["asr"], ["t_asr_res"], C_in=HIDDEN_DIM, C_out=64, kernel_size=1, stride=1, padding=0),
              nd("dec_ctx01", "concat1d_fp32", ["t_asr_res", "t_f0d"], ["t_dec_ctx01"], C2=1),
              nd("dec_ctx012", "concat1d_fp32", ["t_dec_ctx01", "t_nd"], ["t_dec_ctx"], C2=1)]
    b, dec = adain_resblk1d("enc", HIDDEN_DIM + 2, ENC_CH, "style_dec", False, "t_dec_in")
    nodes += b
    for di in range(4):
        last = di == 3
        nodes.append(nd(f"dec{di}_cat", "concat1d_fp32", [dec, "t_dec_ctx"], [f"t_dec{di}_in"], C2=DEC_CTX))
        b, dec = adain_resblk1d(f"dec{di}", (DEC_HIDDEN if last else ENC_CH) + DEC_CTX,
                                UPS_INIT_CH if last else DEC_HIDDEN, "style_dec", last, f"t_dec{di}_in")
        nodes += b
    # Generator
    total_up = math.prod(UPS_RATES) * HOP
    nodes += [nd("gen_f0_up", "upsample_nearest1d_fp32", ["t_f0"], ["t_f0_up"], scale_factor=total_up),
              nd("gen_sine", "sine_gen_fp32", ["t_f0_up"], ["t_sines"], sample_rate=24000, harmonic_num=HARMONIC_NUM,
                 sine_amp=0.1, voiced_threshold=10.0, noise_std=0.003, upsample_scale=total_up, rng=rng_mode),
              nd("gen_l_lin", "seqgemm_fp32", ["t_sines"], ["t_har_lin"], C_in=HARMONIC_NUM + 1, C_out=1),
              nd("gen_l_tanh", "tanh_fp32", ["t_har_lin"], ["t_har_src"]),
              nd("gen_stft", "stft_fp32", ["t_har_src"], ["t_har"], n_fft=NFFT, hop_size=HOP, pad_mode="reflect", real_edge_bins=True)]
    cur = dec
    for i in range(len(UPS_RATES)):
        ch_in, ch_out = UPS_INIT_CH // (2 ** i), UPS_INIT_CH // (2 ** (i + 1))
        nodes.append(nd(f"gen_lr{i}", "leaky_relu_fp32", [cur], [f"t_gen_lr{i}"], alpha=0.1))
        last = i + 1 == len(UPS_RATES)
        nc_k, nc_s = (1, 1) if last else (UPS_RATES[i + 1] * 2, UPS_RATES[i + 1])
        nc_p = 0 if last else (nc_s + 1) // 2
        nodes.append(nd(f"gen_nc{i}", "conv1d_fp32", ["t_har"], [f"t_gen_nc{i}"], C_in=NFFT + 2, C_out=ch_out,
                        kernel_size=nc_k, stride=nc_s, padding=nc_p))
        b, nr = adain_resblk1_gen(f"gen_nr{i}", ch_out, NOISE_KERNELS[i], [1, 3, 5], "style_dec", f"t_gen_nc{i}")
        nodes += b
        uk, us = UPS_KERNELS[i], UPS_RATES[i]
        nodes.append(nd(f"gen_up{i}", "conv_transpose1d_fp32", [f"t_gen_lr{i}"], [f"t_gen_up{i}"], C_in=ch_in,
                        C_out=ch_out, kernel_size=uk, stride=us, padding=(uk - us) // 2))
        up = f"t_gen_up{i}"
        if last:
            nodes.append(nd(f"gen_pad{i}", "reflection_pad1d_fp32", [up], [f"t_gen_pad{i}"]))
            up = f"t_gen_pad{i}"
        nodes.append(nd(f"gen_add_n{i}", "add_fp32", [up, nr], [f"t_gen_xn{i}"]))
        outs = []
        for j, (rk, rd) in enumerate(zip(RB_KERNELS, RB_DILATIONS)):
            b, o = adain_resblk1_gen(f"gen_rb{i}_{j}", ch_out, rk, rd, "style_dec", f"t_gen_xn{i}")
            nodes += b
            outs.append(o)
        nodes += [nd(f"gen_rb{i}_sum01", "add_fp32", [outs[0], outs[1]], [f"t_gen_rb{i}_s01"]),
                  nd(f"gen_rb{i}_sum012", "add_fp32", [f"t_gen_rb{i}_s01", outs[2]], [f"t_gen_rb{i}_s"]),
                  nd(f"gen_rb{i}_avg", "scale_fp32", [f"t_gen_rb{i}_s"], [f"t_gen_rb{i}"], scalar=1.0 / len(RB_KERNELS))]
        cur = f"t_gen_rb{i}"
    nb = NFFT // 2 + 1
    nodes += [nd("gen_final_lr", "leaky_relu_fp32", [cur], ["t_gen_flr"], alpha=0.01),
              nd("gen_post", "conv1d_fp32", ["t_gen_flr"], ["t_gen_post"], C_in=UPS_INIT_CH // 4, C_out=NFFT + 2,
                 kernel_size=7, stride=1, padding=3),
              nd("gen_slice_mag", "slice_channels_fp32", ["t_gen_post"], ["t_gen_mag"], ch_start=0, ch_end=nb),
              nd("gen_slice_phase", "slice_channels_fp32", ["t_gen_post"], ["t_gen_phase"], ch_start=nb, ch_end=2 * nb),
              nd("gen_exp", "exp_fp32", ["t_gen_mag"], ["t_spec"]),
              nd("gen_sin", "sin_fp32", ["t_gen_phase"], ["t_phase"]),
              nd("gen_istft", "istft_fp32", ["t_spec", "t_phase"], ["t_audio"], n_fft=NFFT, hop_size=HOP, normalized=True)]
    return {"model": "kokoro_fp32_82m",
            "inputs": [{"name": "phoneme_ids", "shape": [1, 0, 1, 1], "dtype": "float32"},
                       {"name": "style_dec", "shape": [1, 1, 1, 128], "dtype": "float32"},
                       {"name": "style_pred", "shape": [1, 1, 1, 128], "dtype": "float32"}],
            "outputs": [{"name": "t_audio"}], "nodes": nodes}


# ── weights ─────────────────────────────────────────────────────────────────
class W1X1:
    def __init__(self):
        self.t = {}

    def add(self, name, arr):
        assert len(name) <= 63, name
        assert name not in self.t, name
        arr = np.ascontiguousarray(np.asarray(arr, dtype=np.float32))
        self.t[name] = struct.pack("BBH" + "i" * arr.ndim, 1, 0, arr.ndim, *arr.shape) + arr.tobytes()

    def write(self, path):
        n, base = len(self.t), 12 + len(self.t) * 80
        idx, dat, off = io.BytesIO(), io.BytesIO(), base
        for nm, blob in self.t.items():
            idx.write(nm.encode("ascii").ljust(64, b"\0"))
            idx.write(struct.pack("<QII", off, len(blob), 0))
            dat.write(blob)
            off += len(blob)
        with open(path, "wb") as f:
            f.write(b"W1X1" + struct.pack("<II", 1, n) + idx.getvalue() + dat.getvalue())


def extract(state, w):
    import torch
    sd = {g: {k[7:] if k.startswith("module.") else k: v for k, v in d.items()} for g, d in state.items()}
    used = {g: set() for g in sd}

    def T(g, k, required=True):
        if k not in sd[g]:
            if required:
                raise KeyError(f"{g}:{k}")
            return None
        used[g].add(k)
        return sd[g][k].float().numpy()

    def wn(g, p):
        # torch weight_norm(dim=0): w = g * v / ||v|| (norm over all dims but 0), computed in torch fp32 exactly
        gg, vv = sd[g][p + ".weight_g"], sd[g][p + ".weight_v"]
        used[g].update({p + ".weight_g", p + ".weight_v"})
        return torch._weight_norm(vv, gg, 0).float().numpy()

    def conv(node, g, p, wnorm=True):
        w.add(f"{node}.weight", wn(g, p) if wnorm else T(g, p + ".weight"))
        b = T(g, p + ".bias", required=False)
        if b is not None:
            w.add(f"{node}.bias", b)

    def adain(node, g, p):
        w.add(f"{node}.fc.weight", T(g, p + ".fc.weight"))
        w.add(f"{node}.fc.bias", T(g, p + ".fc.bias"))
        assert p + ".norm.weight" not in sd[g]

    def lstm(node, g, p):
        for k in ("weight_ih_l0", "weight_hh_l0", "bias_ih_l0", "bias_hh_l0", "weight_ih_l0_reverse",
                  "weight_hh_l0_reverse", "bias_ih_l0_reverse", "bias_hh_l0_reverse"):
            w.add(f"{node}.{k}", T(g, f"{p}.{k}"))

    def resblk1d(pfx, g, p, din, dout, ups):
        adain(f"{pfx}_n1", g, p + ".norm1")
        if ups:
            conv(f"{pfx}_pool", g, p + ".pool")
        conv(f"{pfx}_c1", g, p + ".conv1")
        adain(f"{pfx}_n2", g, p + ".norm2")
        conv(f"{pfx}_c2", g, p + ".conv2")
        if din != dout:
            conv(f"{pfx}_sc", g, p + ".conv1x1")

    def resblk_gen(pfx, g, p):
        for di in range(3):
            ip = f"{pfx}_d{di}"
            adain(f"{ip}_n1", g, f"{p}.adain1.{di}")
            w.add(f"{ip}_sk1.alpha", T(g, f"{p}.alpha1.{di}").flatten())
            conv(f"{ip}_c1", g, f"{p}.convs1.{di}")
            adain(f"{ip}_n2", g, f"{p}.adain2.{di}")
            w.add(f"{ip}_sk2.alpha", T(g, f"{p}.alpha2.{di}").flatten())
            conv(f"{ip}_c2", g, f"{p}.convs2.{di}")

    b = "bert"
    w.add("bert_embed.word_weight", T(b, "embeddings.word_embeddings.weight"))
    w.add("bert_embed.pos_weight", T(b, "embeddings.position_embeddings.weight"))
    w.add("bert_embed.layernorm.weight", T(b, "embeddings.LayerNorm.weight"))
    w.add("bert_embed.layernorm.bias", T(b, "embeddings.LayerNorm.bias"))
    w.add("bert_embed.type_weight", T(b, "embeddings.token_type_embeddings.weight")[0:1].flatten())
    w.add("bert_enc_proj.weight", T(b, "encoder.embedding_hidden_mapping_in.weight"))
    w.add("bert_enc_proj.bias", T(b, "encoder.embedding_hidden_mapping_in.bias"))
    al = "encoder.albert_layer_groups.0.albert_layers.0"
    w.add("bert_attn.w_qkv", np.concatenate([T(b, f"{al}.attention.{x}.weight") for x in ("query", "key", "value")], 0))
    w.add("bert_attn.b_qkv", np.concatenate([T(b, f"{al}.attention.{x}.bias") for x in ("query", "key", "value")], 0))
    w.add("bert_attn.w_proj", T(b, f"{al}.attention.dense.weight"))
    w.add("bert_attn.b_proj", T(b, f"{al}.attention.dense.bias"))
    w.add("bert_ff1.weight", T(b, f"{al}.ffn.weight"))
    w.add("bert_ff1.bias", T(b, f"{al}.ffn.bias"))
    w.add("bert_ff2.weight", T(b, f"{al}.ffn_output.weight"))
    w.add("bert_ff2.bias", T(b, f"{al}.ffn_output.bias"))
    w.add("bert_attn_ln.gamma", T(b, f"{al}.attention.LayerNorm.weight"))
    w.add("bert_attn_ln.beta", T(b, f"{al}.attention.LayerNorm.bias"))
    w.add("bert_full_ln.gamma", T(b, f"{al}.full_layer_layer_norm.weight"))
    w.add("bert_full_ln.beta", T(b, f"{al}.full_layer_layer_norm.bias"))
    w.add("bert_enc.weight", T("bert_encoder", "weight"))
    w.add("bert_enc.bias", T("bert_encoder", "bias"))
    te = "text_encoder"
    w.add("te_embed.weight", T(te, "embedding.weight"))
    for ci in range(N_LAYER):
        conv(f"te_conv_{ci}", te, f"cnn.{ci}.0")
        w.add(f"te_ln_{ci}.gamma", T(te, f"cnn.{ci}.1.gamma"))
        w.add(f"te_ln_{ci}.beta", T(te, f"cnn.{ci}.1.beta"))
    lstm("te_lstm", te, "lstm")
    p = "predictor"
    for li in range(N_LAYER):
        lstm(f"de_lstm_{li}", p, f"text_encoder.lstms.{li * 2}")
        w.add(f"de_adaln_{li}.fc.weight", T(p, f"text_encoder.lstms.{li * 2 + 1}.fc.weight"))
        w.add(f"de_adaln_{li}.fc.bias", T(p, f"text_encoder.lstms.{li * 2 + 1}.fc.bias"))
    lstm("pred_lstm", p, "lstm")
    w.add("dur_proj.weight", T(p, "duration_proj.linear_layer.weight"))
    w.add("dur_proj.bias", T(p, "duration_proj.linear_layer.bias"))
    lstm("shared_lstm", p, "shared")
    H = HIDDEN_DIM
    dims = [(H, H, False), (H, H // 2, True), (H // 2, H // 2, False)]
    for bi, (di, do, up) in enumerate(dims):
        resblk1d(f"f0b{bi}", p, f"F0.{bi}", di, do, up)
    conv("f0_proj", p, "F0_proj", wnorm=False)
    for bi, (di, do, up) in enumerate(dims):
        resblk1d(f"nb{bi}", p, f"N.{bi}", di, do, up)
    conv("n_proj", p, "N_proj", wnorm=False)
    d = "decoder"
    conv("dec_f0_conv", d, "F0_conv")
    conv("dec_n_conv", d, "N_conv")
    conv("asr_res", d, "asr_res.0")
    resblk1d("enc", d, "encode", H + 2, ENC_CH, False)
    for di in range(4):
        last = di == 3
        resblk1d(f"dec{di}", d, f"decode.{di}", (DEC_HIDDEN if last else ENC_CH) + DEC_CTX,
                 UPS_INIT_CH if last else DEC_HIDDEN, last)
    w.add("gen_l_lin.weight", T(d, "generator.m_source.l_linear.weight"))
    w.add("gen_l_lin.bias", T(d, "generator.m_source.l_linear.bias"))
    for i in range(2):
        conv(f"gen_nc{i}", d, f"generator.noise_convs.{i}", wnorm=False)
        resblk_gen(f"gen_nr{i}", d, f"generator.noise_res.{i}")
        conv(f"gen_up{i}", d, f"generator.ups.{i}")
        for j in range(3):
            resblk_gen(f"gen_rb{i}_{j}", d, f"generator.resblocks.{i * 3 + j}")
    conv("gen_post", d, "generator.conv_post")
    # torch.stft weights: periodic Hann (torch.hann_window default), computed in float64 then rounded
    n = np.arange(NFFT, dtype=np.float64)
    k = np.arange(NFFT // 2 + 1, dtype=np.float64)
    win = 0.5 * (1.0 - np.cos(2.0 * np.pi * n / NFFT))
    ang = 2.0 * np.pi * np.outer(k, n) / NFFT
    w.add("gen_stft.w_real", (np.cos(ang) * win).astype(np.float32))
    w.add("gen_stft.w_imag", (-np.sin(ang) * win).astype(np.float32))
    unused = {g: sorted(set(sd[g]) - used[g]) for g in sd}
    return {g: v for g, v in unused.items() if v}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--assets", required=True, help="prepared hexgrad/Kokoro-82M snapshot dir")
    ap.add_argument("--out", required=True)
    ap.add_argument("--rng", default="torch_cpu", choices=["torch_cpu", "none"])
    ap.add_argument("--wino-phase", action="store_true", help="mark dilated generator convs for Winograd phase convs")
    ap.add_argument("--arch-only", action="store_true")
    a = ap.parse_args()
    global WINO_PHASE
    WINO_PHASE = a.wino_phase
    import torch
    os.makedirs(os.path.join(a.out, "voices"), exist_ok=True)
    arch = build_arch(a.rng)
    with open(os.path.join(a.out, "kokoro_fp32_arch.json"), "w") as f:
        json.dump(arch, f, indent=1)
    if a.arch_only:
        return
    state = torch.load(os.path.join(a.assets, "kokoro-v1_0.pth"), map_location="cpu", weights_only=True)
    w = W1X1()
    unused = extract(state, w)
    w.write(os.path.join(a.out, "kokoro_fp32.bin"))
    vdir = os.path.join(a.assets, "voices")
    for fn in sorted(os.listdir(vdir)):
        if fn.endswith(".pt"):
            v = torch.load(os.path.join(vdir, fn), weights_only=True).float().numpy().reshape(-1, 256)
            v.astype(np.float32).tofile(os.path.join(a.out, "voices", fn[:-3] + ".bin"))
    manifest = {"nodes": len(arch["nodes"]), "tensors": len(w.t), "unused_checkpoint_keys": unused,
                "files": {}}
    for root, _, files in os.walk(a.out):
        for fn in sorted(files):
            pth = os.path.join(root, fn)
            if fn == "convert-manifest.json":
                continue
            manifest["files"][os.path.relpath(pth, a.out)] = hashlib.sha256(open(pth, "rb").read()).hexdigest()
    with open(os.path.join(a.out, "convert-manifest.json"), "w") as f:
        json.dump(manifest, f, indent=1)
    print(json.dumps({k: manifest[k] for k in ("nodes", "tensors", "unused_checkpoint_keys")}))


if __name__ == "__main__":
    main()
