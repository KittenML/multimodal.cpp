"""Export a Kyutai TTS 1.6B model pack for the native Multimodal.cpp HIP plugin (offline preparation step).

Run once per model revision on a build host (never in the serving path). It loads the pinned upstream
checkpoint with moshi (the parity reference), and writes, under --out:

  lm.safetensors     backbone + depformer weights under canonical names (bf16, the checkpoint's own values;
                     RMSNorm alphas widened to fp32, exactly), plus derived lookup tables computed with the
                     upstream modules themselves (demuxed text embeddings, low-rank depformer embeddings)
  mimi.safetensors   Mimi decoder (fp32): codebooks, projections, transformer, SEANet convs re-laid out for
                     channels-last GEMMs (W[co][ci][k] -> [co][k*ci]; ConvTranspose W[ci][co][k] -> [k*co][ci])
  voices/<name>.safetensors   conditioning of one voice at one cfg value: cond_sum [2048] and the 16 layers'
                     cross-attention K/V [16, 2, H, Lc, D] (computed with the upstream modules, as the step
                     program prototype does)
  tokenizer.model    the SentencePiece model (copied)
  pack.json          revision, settings, dims, sha256 of every file

Usage: python export_pack.py --assets assets/kyutai --out packs/kyutai [--voices a.safetensors,...]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
from pathlib import Path

import torch
from safetensors.torch import save_file

REV = "f65439609986c392cb12df63938abcc550c3fb15"
DEFAULT_VOICE = "expresso/ex03-ex01_happy_001_channel1_334s.wav"
SETTINGS = {"n_q": 32, "temperature": 0.6, "cfg_coef": 2.0, "padding_between": 1, "initial_padding": 2,
            "max_padding": 8, "final_padding": 4, "padding_bonus": 0.0}


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def load_tts(assets: Path, device: str):
    from moshi.models import loaders
    from moshi.models.tts import TTSModel
    model_dir = assets / "model"
    cfg = json.loads((model_dir / "config.json").read_text())
    info = loaders.CheckpointInfo.from_hf_repo(
        "kyutai/tts-1.6b-en_fr", revision=REV, config_path=str(model_dir / "config.json"),
        moshi_weights=str(model_dir / cfg["moshi_name"]), mimi_weights=str(model_dir / cfg["mimi_name"]),
        tokenizer=str(model_dir / cfg["tokenizer_name"]))
    tts = TTSModel.from_checkpoint_info(
        info, n_q=SETTINGS["n_q"], temp=SETTINGS["temperature"], device=device, dtype=torch.bfloat16,
        initial_padding=SETTINGS["initial_padding"], max_padding=SETTINGS["max_padding"],
        final_padding=SETTINGS["final_padding"], padding_bonus=SETTINGS["padding_bonus"])
    return tts, cfg, model_dir


def c(t: torch.Tensor) -> torch.Tensor:
    return t.detach().contiguous().cpu()


def alpha32(norm) -> torch.Tensor:
    assert hasattr(norm, "alpha") and abs(norm.eps - 1e-8) < 1e-12, (type(norm), getattr(norm, "eps", None))
    return c(norm.alpha.reshape(-1).float())


@torch.no_grad()
def export_lm(tts, out: Path) -> dict:
    lm = tts.lm
    T: dict[str, torch.Tensor] = {}
    assert lm.n_q == 32 and lm.dep_q == 32 and lm.dim == 2048 and lm.card == 2048 and lm.text_card == 8000
    for cb in range(32):
        e = lm.emb[cb]
        assert e.norm is None and e.low_rank is None and not e.demux_second_stream and e.weight.shape == (2049, 2048)
    T["emb"] = c(torch.stack([lm.emb[cb].weight for cb in range(32)], 0))
    te = lm.text_emb
    assert te.demux_second_stream and te.low_rank is None and te.weight.shape == (8001, 2048)
    T["text_t1"] = c(te.out1(te.weight))           # out1(E[left]) for every left id, module arithmetic (bf16)
    T["text_t2"] = c(te.out2(te.weight))
    for i, layer in enumerate(lm.transformer.layers):
        sa, ca = layer.self_attn, layer.cross_attention
        assert len(sa.in_projs) == 1 and sa.kv_repeat == 1 and sa.rope is not None and sa.context == 500
        T[f"L{i}.sa_in"] = c(sa.in_projs[0].weight)
        T[f"L{i}.sa_out"] = c(sa.out_projs[0].weight)
        T[f"L{i}.n1"] = alpha32(layer.norm1)
        T[f"L{i}.n2"] = alpha32(layer.norm2)
        T[f"L{i}.ca_q"] = c(ca.in_projs[0].weight[:2048])
        T[f"L{i}.ca_out"] = c(ca.out_projs[0].weight)
        assert isinstance(layer.norm_cross, torch.nn.LayerNorm) and abs(layer.norm_cross.eps - 1e-5) < 1e-12
        T[f"L{i}.nc_w"] = c(layer.norm_cross.weight)
        T[f"L{i}.nc_b"] = c(layer.norm_cross.bias)
        g = layer.gating
        assert g.linear_in.weight.shape == (11264, 2048) and g.linear_out.weight.shape == (2048, 5632)
        T[f"L{i}.ff_in"] = c(g.linear_in.weight)
        T[f"L{i}.ff_out"] = c(g.linear_out.weight)
        for m in (layer.layer_scale_1, layer.layer_scale_2, layer.layer_scale_cross):
            assert isinstance(m, torch.nn.Identity)
    T["out_norm"] = alpha32(lm.out_norm)
    T["text_linear"] = c(lm.text_linear.weight)
    assert lm.text_linear.bias is None and lm.text_linear.weight.shape == (8000, 2048)
    # depformer
    assert len(lm.depformer_in) == 11
    T["dep_in"] = c(torch.cat([m.weight for m in lm.depformer_in], 0))
    dte = lm.depformer_text_emb
    assert dte.demux_second_stream and dte.weight.shape == (8001, 128)
    T["dep_text_t1"] = c(dte.out1(dte.weight))
    T["dep_text_t2"] = c(dte.out2(dte.weight))
    tabs = []
    for k in range(1, 32):
        emb = lm.depformer_emb[k - 1]
        ids = torch.arange(emb.num_embeddings, device=emb.weight.device)[None]
        tabs.append(emb(ids)[0].to(lm.dtype))   # module semantics: low_rank(E[ids])
    T["dep_emb"] = c(torch.stack(tabs, 0))      # [31, 2049, 1024]
    sched = list(lm.depformer_weights_per_step_schedule)
    for l, layer in enumerate(lm.depformer.layers):
        sa = layer.self_attn
        assert len(sa.in_projs) == 11 and sa.rope is None
        for s in range(11):
            T[f"D{l}.qkv{s}"] = c(sa.in_projs[s].weight)
            T[f"D{l}.o{s}"] = c(sa.out_projs[s].weight)
            T[f"D{l}.gu{s}"] = c(layer.gating[s].linear_in.weight)
            T[f"D{l}.down{s}"] = c(layer.gating[s].linear_out.weight)
        T[f"D{l}.n1"] = alpha32(layer.norm1)
        T[f"D{l}.n2"] = alpha32(layer.norm2)
    for k in range(32):
        assert isinstance(lm.depformer_norms[k], torch.nn.Identity)
        T[f"head{k}"] = c(lm.linears[k].weight)
    for k, v in T.items():
        if v.dtype not in (torch.bfloat16, torch.float32):
            raise TypeError(k, v.dtype)
    save_file(T, str(out / "lm.safetensors"), metadata={"revision": REV})
    return {"sched": sched, "delays": list(lm.delays), "context": lm.context,
            "initial_audio": lm.initial_token_id, "initial_text": lm.text_initial_token_id,
            "zero": lm.zero_token_id, "ungenerated": lm.ungenerated_token_id,
            "text_card_in": te.num_embeddings}


@torch.no_grad()
def export_mimi(tts, out: Path) -> dict:
    mimi = tts.mimi
    T: dict[str, torch.Tensor] = {}
    q = mimi.quantizer
    assert q.n_q_semantic == 1
    first = q.rvq_first.vq.layers[0]._codebook.embedding
    T["q_first_cb"] = c(first.float())
    T["q_rest_cb"] = c(torch.stack([l._codebook.embedding.float() for l in q.rvq_rest.vq.layers[:31]], 0))
    for name, rvq in (("first", q.rvq_first), ("rest", q.rvq_rest)):
        for l in rvq.vq.layers:
            assert isinstance(l.project_out, torch.nn.Identity)
        op = rvq.output_proj
        assert op.kernel_size == (1,) and tuple(op.weight.shape) == (512, 256, 1), op
        T[f"q_{name}_proj"] = c(op.weight[:, :, 0].float())
        assert op.bias is None
    up = mimi.upsample.convtr.convtr.convtr
    assert up.groups == 512 and up.kernel_size == (4,) and up.stride == (2,) and up.bias is None
    T["up_w"] = c(up.weight[:, 0, :].float())   # [512, 4]
    tr = mimi.decoder_transformer
    assert tr.input_proj is None and isinstance(tr.output_projs[0], torch.nn.Identity)
    for i, layer in enumerate(tr.transformer.layers):
        sa = layer.self_attn
        assert sa.context == 250 and sa.rope is not None and len(sa.in_projs) == 1
        T[f"T{i}.ln1_w"] = c(layer.norm1.weight.float()); T[f"T{i}.ln1_b"] = c(layer.norm1.bias.float())
        T[f"T{i}.ln2_w"] = c(layer.norm2.weight.float()); T[f"T{i}.ln2_b"] = c(layer.norm2.bias.float())
        assert abs(layer.norm1.eps - 1e-5) < 1e-12
        T[f"T{i}.in"] = c(sa.in_projs[0].weight.float())
        T[f"T{i}.out"] = c(sa.out_projs[0].weight.float())
        T[f"T{i}.ls1"] = c(layer.layer_scale_1.scale.float())
        T[f"T{i}.ls2"] = c(layer.layer_scale_2.scale.float())
        T[f"T{i}.l1"] = c(layer.linear1.weight.float())
        T[f"T{i}.l2"] = c(layer.linear2.weight.float())
        assert layer.linear1.bias is None and layer.linear2.bias is None
    from moshi.modules.conv import StreamingConv1d, StreamingConvTranspose1d
    from moshi.modules.seanet import SEANetResnetBlock
    mods = list(mimi.decoder.model)
    convs = []

    def conv_w(m):   # nn.Conv1d [co, ci, k] -> [co, k*ci]
        cv = m.conv.conv
        assert cv.groups == 1 and cv.stride == (1,)
        w = cv.weight.float()
        return c(w.permute(0, 2, 1).reshape(w.shape[0], -1)), c(cv.bias.float()), cv.kernel_size[0], cv.dilation[0]

    def convtr_w(m):  # nn.ConvTranspose1d [ci, co, k] -> [k*co, ci]
        ct = m.convtr.convtr
        assert ct.groups == 1
        w = ct.weight.float()
        ci, co, k = w.shape
        return c(w.permute(2, 1, 0).reshape(k * co, ci)), c(ct.bias.float()), k, ct.stride[0]

    assert isinstance(mods[0], StreamingConv1d)
    T["s_c0_w"], T["s_c0_b"], k0, d0 = conv_w(mods[0])
    assert (k0, d0) == (7, 1)
    blk = 0
    i = 1
    while i < len(mods):
        m = mods[i]
        if isinstance(m, torch.nn.ELU) and i + 1 < len(mods) and isinstance(mods[i + 1], StreamingConvTranspose1d):
            assert m.alpha == 1.0
            T[f"s_b{blk}_tr_w"], T[f"s_b{blk}_tr_b"], kk, ss = convtr_w(mods[i + 1])
            assert kk == 2 * ss
            rb = mods[i + 2]
            assert isinstance(rb, SEANetResnetBlock) and isinstance(rb.shortcut, torch.nn.Identity)
            seq = list(rb.block)
            assert isinstance(seq[0], torch.nn.ELU) and isinstance(seq[2], torch.nn.ELU)
            T[f"s_b{blk}_ra_w"], T[f"s_b{blk}_ra_b"], ka, da = conv_w(seq[1])
            T[f"s_b{blk}_rb_w"], T[f"s_b{blk}_rb_b"], kb, db = conv_w(seq[3])
            assert (ka, da, kb, db) == (3, 1, 1, 1), (ka, da, kb, db)
            convs.append({"stride": ss, "kernel": kk})
            blk += 1
            i += 3
        elif isinstance(m, torch.nn.ELU) and isinstance(mods[i + 1], StreamingConv1d):
            T["s_cf_w"], T["s_cf_b"], kf, df = conv_w(mods[i + 1])
            assert (kf, df) == (3, 1)
            i += 2
        else:
            raise RuntimeError(f"unexpected decoder module {i}: {type(m)}")
    assert blk == 4 and [b["stride"] for b in convs] == [8, 6, 5, 4]
    save_file(T, str(out / "mimi.safetensors"), metadata={"revision": REV})
    return {"blocks": convs, "frame_samples": 1920}


@torch.no_grad()
def export_voice(tts, voice_file: Path, out: Path, name: str, cfg_coef: float) -> dict:
    lm = tts.lm
    cond = tts.make_condition_attributes([voice_file], cfg_coef=cfg_coef)
    ct = lm.condition_provider.prepare_and_provide([cond])
    cond_sum = lm.fuser.get_sum(ct).to(lm.dtype).reshape(-1)
    cross = lm.fuser.get_cross(ct).to(lm.dtype)
    ks, vs = [], []
    for layer in lm.transformer.layers:
        k, v = layer.cross_attention._compute_cross_attention(cross, cross)   # [1, H, Lc, D]
        ks.append(k[0]); vs.append(v[0])
    kv = torch.stack([torch.stack(ks, 0), torch.stack(vs, 0)], 1)   # [16, 2, H, Lc, D]
    out.parent.mkdir(parents=True, exist_ok=True)
    save_file({"cond_sum": c(cond_sum), "cross_kv": c(kv)}, str(out),
              metadata={"voice": name, "cfg_coef": str(cfg_coef), "revision": REV})
    return {"name": name, "cfg_coef": cfg_coef, "cross_len": int(cross.shape[1]), "file": str(out.name)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--assets", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--voices", default=DEFAULT_VOICE, help="comma-separated voice names under assets/voices")
    a = ap.parse_args()
    assets, out = Path(a.assets), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    tts, cfg, model_dir = load_tts(assets, a.device)
    meta = {"schema": "multimodal.kyutai.pack.v1", "model": "kyutai/tts-1.6b-en_fr", "revision": REV,
            "settings": SETTINGS, "delay_steps": tts.delay_steps, "final_padding": tts.final_padding,
            "machine": {"card": tts.machine.token_ids.card, "new_word": 0, "pad": 3, "main": 1, "other": 2,
                        "second_stream_ahead": tts.machine.second_stream_ahead,
                        "max_padding": tts.machine.max_padding, "initial_padding": tts.machine.initial_padding},
            "multi_speaker": bool(tts.multi_speaker), "frame_rate": tts.mimi.frame_rate}
    meta["lm"] = export_lm(tts, out)
    meta["mimi"] = export_mimi(tts, out)
    shutil.copyfile(model_dir / cfg["tokenizer_name"], out / "tokenizer.model")
    meta["voices"] = []
    for i, v in enumerate([x for x in a.voices.split(",") if x]):
        vf = assets / "voices" / (v + tts.voice_suffix)
        safe = v.replace("/", "__")
        meta["voices"].append(export_voice(tts, vf, out / "voices" / f"{safe}.safetensors", v, SETTINGS["cfg_coef"]))
    meta["default_voice"] = meta["voices"][0]["name"]
    meta["files"] = {p.relative_to(out).as_posix(): sha256(p) for p in sorted(out.rglob("*"))
                     if p.is_file() and p.name != "pack.json"}
    (out / "pack.json").write_text(json.dumps(meta, indent=1))
    print(json.dumps({k: meta[k] for k in ("delay_steps", "final_padding", "machine", "voices")}))
    print("PACK_OK", out)


if __name__ == "__main__":
    main()
