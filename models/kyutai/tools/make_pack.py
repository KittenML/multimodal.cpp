"""Kyutai TTS 1.6B -> Multimodal.cpp model pack (offline asset tool; never in the serving path).

Writes <out>/weights.safetensors, <out>/config.json, <out>/tokenizer.model and one
<out>/voices/<id>.safetensors per voice. The C++ plugin (models/kyutai/cuda) reads only these.

What is precomputed here (exact functions of the checkpoint, computed once with the same torch ops
the reference uses per step):
  * text embedding demux tables: out1(emb.weight), out2(emb.weight) for the backbone (2048-d) and
    the depformer (low-rank 128 -> 1024); depformer low-rank audio embeddings low_rank(emb.weight);
  * the summed conditioning vector (control 'ok' + cfg '2.0' LUTs) and, per voice, the cross-attention
    K/V of every backbone layer (the reference recomputes them per request);
  * Mimi: per-codebook quantizer tables projected by the output 1x1 convs (fp32), the depthwise
    upsample ConvTranspose expanded to a dense [Cin, K*Cout] GEMM operand, SEANet conv weights as
    [Cout, K*Cin] (tap-major) and ConvTranspose weights as [Cin, K*Cout] (tap-major).

python -m models.kyutai.tools.make_pack --assets assets/kyutai --out packs/kyutai
"""
import argparse
import hashlib
import json
import shutil
from pathlib import Path


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--assets", default="assets/kyutai")
    p.add_argument("--out", required=True)
    p.add_argument("--voices", nargs="*", default=None,
                   help="voice ids (paths under assets/voices without the .<sig>@<epoch>.safetensors suffix); "
                        "default: the pinned voice")
    a = p.parse_args()
    import torch
    from safetensors.torch import save_file
    from models.kyutai.tools.source import load, FIXED
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    assets = Path(a.assets)
    out = Path(a.out)
    (out / "voices").mkdir(parents=True, exist_ok=True)
    tts, cond, pins = load(assets, "cuda", "bfloat16")
    lm = tts.lm
    bf = torch.bfloat16
    T = {}

    def put(name, t, dtype=None):
        t = t.detach()
        if dtype is not None:
            t = t.to(dtype)
        T[name] = t.contiguous().cpu()

    with torch.no_grad():
        # ---------------- backbone
        L = len(lm.transformer.layers)
        dim = lm.dim
        for cb in range(lm.n_q):
            e = lm.emb[cb]
            assert e.low_rank is None and e.norm is None and not e.demux_second_stream
        put("emb", torch.stack([lm.emb[cb].weight for cb in range(lm.n_q)]), bf)
        te = lm.text_emb
        assert te.demux_second_stream and te.low_rank is None and te.norm is None
        put("text_t1", te.out1(te.weight), bf)
        put("text_t2", te.out2(te.weight), bf)
        ct = lm.condition_provider.prepare_and_provide([cond])
        put("cond_sum", lm.fuser.get_sum(ct).to(bf).reshape(-1))
        for li, layer in enumerate(lm.transformer.layers):
            sa = layer.self_attn
            assert sa.kv_repeat == 1 and len(sa.in_projs) == 1 and sa.in_projs[0].bias is None
            assert isinstance(layer.layer_scale_1, torch.nn.Identity)
            assert isinstance(layer.layer_scale_2, torch.nn.Identity)
            assert isinstance(layer.layer_scale_cross, torch.nn.Identity)
            put(f"l{li}.norm1", layer.norm1.alpha.reshape(-1), torch.float32)
            put(f"l{li}.qkv", sa.in_projs[0].weight, bf)
            put(f"l{li}.o", sa.out_projs[0].weight, bf)
            put(f"l{li}.lnx_w", layer.norm_cross.weight, torch.float32)
            put(f"l{li}.lnx_b", layer.norm_cross.bias, torch.float32)
            ca = layer.cross_attention
            put(f"l{li}.cq", ca.in_projs[0].weight[:dim], bf)
            put(f"l{li}.co", ca.out_projs[0].weight, bf)
            put(f"l{li}.norm2", layer.norm2.alpha.reshape(-1), torch.float32)
            put(f"l{li}.ffn_in", layer.gating.linear_in.weight, bf)
            put(f"l{li}.ffn_out", layer.gating.linear_out.weight, bf)
        put("out_norm", lm.out_norm.alpha.reshape(-1), torch.float32)
        assert lm.text_linear.bias is None
        put("text_linear", lm.text_linear.weight, bf)
        # ---------------- depformer
        put("dep_in", torch.stack([m.weight for m in lm.depformer_in]), bf)
        dte = lm.depformer_text_emb
        assert dte.demux_second_stream
        put("dep_text_t1", dte.out1(dte.weight), bf)
        put("dep_text_t2", dte.out2(dte.weight), bf)
        tabs = []
        for k, e in enumerate(lm.depformer_emb):
            assert e.norm is None and not e.demux_second_stream
            w = e.weight
            tabs.append(e.low_rank(w) if e.low_rank is not None else w)
        put("dep_emb", torch.stack(tabs), bf)
        for k in range(lm.dep_q):
            assert isinstance(lm.depformer_norms[k], torch.nn.Identity)
            assert lm.linears[k].bias is None
        put("dep_linears", torch.stack([m.weight for m in lm.linears]), bf)
        Ld = len(lm.depformer.layers)
        nw = len(lm.depformer.layers[0].self_attn.in_projs)
        for li, layer in enumerate(lm.depformer.layers):
            sa = layer.self_attn
            assert sa.rope is None and sa.kv_repeat == 1
            assert isinstance(layer.layer_scale_1, torch.nn.Identity)
            put(f"d{li}.norm1", layer.norm1.alpha.reshape(-1), torch.float32)
            put(f"d{li}.norm2", layer.norm2.alpha.reshape(-1), torch.float32)
            put(f"d{li}.qkv", torch.stack([m.weight for m in sa.in_projs]), bf)
            put(f"d{li}.o", torch.stack([m.weight for m in sa.out_projs]), bf)
            put(f"d{li}.ffn_in", torch.stack([g.linear_in.weight for g in layer.gating]), bf)
            put(f"d{li}.ffn_out", torch.stack([g.linear_out.weight for g in layer.gating]), bf)

        # ---------------- Mimi (fp32)
        mimi = tts.mimi
        f32 = torch.float32
        q = mimi.quantizer
        tables, bias = [], torch.zeros(q.rvq_first.output_proj.weight.shape[0] if hasattr(q.rvq_first.output_proj, "weight") else 512, device="cuda")
        for rvq, n in ((q.rvq_first, q.rvq_first.n_q), (q.rvq_rest, mimi.num_codebooks - q.rvq_first.n_q)):
            proj = rvq.output_proj
            for k in range(n):
                layer = rvq.vq.layers[k]
                emb = layer._codebook.embedding.float()              # [bins, d]
                x = layer.project_out(emb)                            # Identity when dims match
                x = x.t()[None]                                       # [1, d, bins]
                y = proj(x)[0].t() if not isinstance(proj, torch.nn.Identity) else x[0].t()
                b = proj(torch.zeros_like(x[:, :, :1]))[0, :, 0] if not isinstance(proj, torch.nn.Identity) else 0
                tables.append((y - b).float())
            if not isinstance(proj, torch.nn.Identity):
                bias = bias + proj(torch.zeros(1, proj.in_channels, 1, device="cuda"))[0, :, 0]
        put("m.q_table", torch.stack(tables), f32)                      # [32, 2048, 512]
        put("m.q_bias", bias, f32)
        up = mimi.upsample.convtr.convtr.convtr
        w = up.weight.float()                                          # [Cin, Cout/groups, K]
        Cin, K, G = w.shape[0], w.shape[2], up.groups
        Cout = w.shape[1] * G
        dense = torch.zeros(Cin, K, Cout, device=w.device)
        per = Cin // G
        for ci in range(Cin):
            g = ci // per
            for j in range(w.shape[1]):
                dense[ci, :, g * w.shape[1] + j] = w[ci, j, :]
        assert up.bias is None
        put("m.up_w", dense.reshape(Cin, K * Cout), f32)
        ops = [{"op": "upsample", "cin": Cin, "cout": Cout, "k": K, "stride": up.stride[0], "w": "m.up_w"}]
        dt = mimi.decoder_transformer
        assert dt.input_proj is None and all(isinstance(m, torch.nn.Identity) for m in dt.output_projs)
        tr = dt.transformer
        assert tr.positional_embedding == "rope"
        tlayers = []
        for i, layer in enumerate(tr.layers):
            sa = layer.self_attn
            assert sa.kv_repeat == 1 and layer.linear1.bias is None and layer.linear2.bias is None
            put(f"m.t{i}.ln1_w", layer.norm1.weight, f32)
            put(f"m.t{i}.ln1_b", layer.norm1.bias, f32)
            put(f"m.t{i}.qkv", sa.in_projs[0].weight, f32)
            put(f"m.t{i}.o", sa.out_projs[0].weight, f32)
            put(f"m.t{i}.ls1", layer.layer_scale_1.scale, f32)
            put(f"m.t{i}.ln2_w", layer.norm2.weight, f32)
            put(f"m.t{i}.ln2_b", layer.norm2.bias, f32)
            put(f"m.t{i}.fc1", layer.linear1.weight, f32)
            put(f"m.t{i}.fc2", layer.linear2.weight, f32)
            put(f"m.t{i}.ls2", layer.layer_scale_2.scale, f32)
            tlayers.append({"ln_eps": layer.norm1.eps, "heads": sa.num_heads, "context": sa.context,
                            "ffn": layer.linear1.weight.shape[0]})
        ops.append({"op": "transformer", "layers": len(tr.layers), "d_model": tr.layers[0].self_attn.embed_dim,
                    "heads": tlayers[0]["heads"], "context": tlayers[0]["context"], "ffn": tlayers[0]["ffn"],
                    "ln_eps": tlayers[0]["ln_eps"], "max_period": tr.max_period,
                    "activation": "gelu_erf"})
        from moshi.modules.conv import StreamingConv1d, StreamingConvTranspose1d
        from moshi.modules.seanet import SEANetResnetBlock
        n = {"conv": 0, "convtr": 0, "res": 0}

        def conv_op(m, prefix):
            c = m.conv.conv
            assert c.stride[0] == 1 and c.groups == 1 and m.pad_mode == "constant"
            wt = c.weight.float()                                      # [Cout, Cin, K]
            put(prefix + "_w", wt.permute(0, 2, 1).reshape(wt.shape[0], -1), f32)   # [Cout, K*Cin]
            put(prefix + "_b", c.bias if c.bias is not None else torch.zeros(wt.shape[0]), f32)
            return {"cin": wt.shape[1], "cout": wt.shape[0], "k": wt.shape[2], "dil": c.dilation[0],
                    "w": prefix + "_w", "b": prefix + "_b"}
        for m in mimi.decoder.model:
            if isinstance(m, StreamingConv1d):
                i = n["conv"]; n["conv"] += 1
                ops.append({"op": "conv", **conv_op(m, f"m.c{i}")})
            elif isinstance(m, torch.nn.ELU):
                ops.append({"op": "elu", "alpha": float(m.alpha)})
            elif isinstance(m, StreamingConvTranspose1d):
                i = n["convtr"]; n["convtr"] += 1
                c = m.convtr.convtr
                assert c.groups == 1
                wt = c.weight.float()                                  # [Cin, Cout, K]
                put(f"m.u{i}_w", wt.permute(0, 2, 1).reshape(wt.shape[0], -1), f32)   # [Cin, K*Cout]
                put(f"m.u{i}_b", c.bias if c.bias is not None else torch.zeros(wt.shape[1]), f32)
                ops.append({"op": "convtr", "cin": wt.shape[0], "cout": wt.shape[1], "k": wt.shape[2],
                            "stride": c.stride[0], "w": f"m.u{i}_w", "b": f"m.u{i}_b"})
            elif isinstance(m, SEANetResnetBlock):
                i = n["res"]; n["res"] += 1
                assert isinstance(m.shortcut, torch.nn.Identity)
                sub = []
                for j, bm in enumerate(m.block):
                    if isinstance(bm, torch.nn.ELU):
                        sub.append({"op": "elu", "alpha": float(bm.alpha)})
                    else:
                        sub.append({"op": "conv", **conv_op(bm, f"m.r{i}_{j}")})
                ops.append({"op": "res", "block": sub})
            else:
                raise RuntimeError(f"unexpected Mimi decoder module {type(m)}")

        # ---------------- voices
        voices = a.voices or [FIXED["voice"]]
        suffix = tts.voice_suffix
        vlist = []
        for vid in voices:
            vpath = assets / "voices" / (vid + suffix)
            c = tts.make_condition_attributes([vpath], cfg_coef=FIXED["cfg_coef"])
            ctv = lm.condition_provider.prepare_and_provide([c])
            s = lm.fuser.get_sum(ctv).to(bf).reshape(-1)
            assert torch.equal(s.cpu(), T["cond_sum"]), "cond_sum must not depend on the voice"
            cross = lm.fuser.get_cross(ctv).to(bf)
            kv = []
            for layer in lm.transformer.layers:
                k, v = layer.cross_attention._compute_cross_attention(cross, cross)
                kv.append(torch.stack([k[0], v[0]]))                  # [2, H, Lc, D]
            kv = torch.stack(kv).contiguous().cpu()                    # [L, 2, H, Lc, D]
            safe = hashlib.sha256(vid.encode()).hexdigest()[:16]
            save_file({"cross_kv": kv}, str(out / "voices" / f"{safe}.safetensors"))
            vlist.append({"id": vid, "file": f"voices/{safe}.safetensors", "cross_len": kv.shape[3],
                          "source_sha256": hashlib.sha256(vpath.read_bytes()).hexdigest()})

    save_file(T, str(out / "weights.safetensors"))
    tok_name = json.loads((assets / "model" / "config.json").read_text())["tokenizer_name"]
    shutil.copy(assets / "model" / tok_name, out / "tokenizer.model")
    tid = tts.machine.token_ids
    cfg = {
        "format": "multimodal-kyutai-pack/1",
        "model": "kyutai/tts-1.6b-en_fr", "revision": "f65439609986c392cb12df63938abcc550c3fb15",
        "dim": lm.dim, "layers": L, "heads": lm.transformer.layers[0].self_attn.num_heads,
        "ffn_hidden": lm.transformer.layers[0].gating.linear_out.weight.shape[1],
        "context": lm.context, "rope_max_period": float(lm.transformer.rope.max_period),
        "rms_eps": float(lm.out_norm.eps), "ln_cross_eps": float(lm.transformer.layers[0].norm_cross.eps),
        "text_card": lm.text_card, "card": lm.card, "n_q": lm.n_q, "dep_q": lm.dep_q,
        "delays": list(lm.delays), "dep_dim": lm.depformer.layers[0].self_attn.embed_dim,
        "dep_layers": Ld, "dep_heads": lm.depformer.layers[0].self_attn.num_heads,
        "dep_ffn_hidden": lm.depformer.layers[0].gating[0].linear_out.weight.shape[1],
        "dep_weights": nw, "dep_schedule": list(lm.depformer_weights_per_step_schedule),
        "delay_steps": tts.delay_steps, "final_padding": tts.final_padding, "temp": tts.temp,
        "text_topk": 25, "audio_topk": 250,
        "token_ids": {"card": tid.card, "new_word": tid.new_word, "pad": tid.pad, "main": tid.main,
                      "other": tid.other, "zero": tid.zero, "ungenerated": tid.ungenerated},
        "machine": {"initial_padding": tts.machine.initial_padding, "max_padding": tts.machine.max_padding,
                    "second_stream_ahead": tts.machine.second_stream_ahead},
        "padding_between": FIXED["padding_between"], "multi_speaker": bool(tts.multi_speaker),
        "frame_rate": float(mimi.frame_rate), "sample_rate": int(mimi.sample_rate),
        "frame_size": int(mimi.frame_size), "mimi_codebooks": int(mimi.num_codebooks),
        "mimi_ops": ops, "voices": vlist, "default_voice": voices[0], "cfg_coef": FIXED["cfg_coef"],
    }
    (out / "config.json").write_text(json.dumps(cfg, indent=1))
    print(json.dumps({"tensors": len(T), "bytes": sum(t.numel() * t.element_size() for t in T.values()),
                      "voices": len(vlist), "cross_len": vlist[0]["cross_len"]}))


if __name__ == "__main__":
    main()
