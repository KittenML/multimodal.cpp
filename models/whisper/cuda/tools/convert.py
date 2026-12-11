"""Convert the pinned OpenAI large-v3-turbo checkpoint into a Multimodal.cpp Whisper pack (T0 numerics).

T0 = the board reference's `fp16-norm-fp32` mode (asr/worker.py:98-104): every weight fp16, LayerNorm
weights fp32. The pack stores exactly those values; fused tensors are concatenations (no arithmetic),
except the k-projection bias, which does not exist upstream and is stored as exact zeros.

Outputs (in --out):
  whisper.vcw   : b"VCW1" + u64 json_len + json index + 256-aligned raw tensor blobs
  meta.json     : dims, special tokens, suppress ids, decode options (read from upstream DecodingTask)
  vocab.bin     : u32 n + per id (u32 len + bytes) for ids < timestamp_begin (detokenizer table)
Run with the reference venv: path/to/python -I convert.py --checkpoint ... --out ...
"""
import argparse
import hashlib
import json
import struct
from pathlib import Path

import numpy as np
import torch
import whisper
from whisper.decoding import DecodingOptions, DecodingTask, SuppressBlank, SuppressTokens
from whisper.tokenizer import get_tokenizer


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    model = whisper.load_model(a.checkpoint, device="cpu")
    # Reference T0 policy (asr/worker.py:101-104).
    model.half()
    for m in model.modules():
        if isinstance(m, whisper.model.LayerNorm):
            m.float()
    dims = model.dims
    sd = {k: v.detach().contiguous() for k, v in model.state_dict().items()}
    tensors = {}

    def put(name, t):
        tensors[name] = t.contiguous()

    def fuse_qkv(prefix, dst):
        q_w, k_w, v_w = sd[f"{prefix}.query.weight"], sd[f"{prefix}.key.weight"], sd[f"{prefix}.value.weight"]
        q_b, v_b = sd[f"{prefix}.query.bias"], sd[f"{prefix}.value.bias"]
        put(f"{dst}.qkv.weight", torch.cat([q_w, k_w, v_w], 0))
        put(f"{dst}.qkv.bias", torch.cat([q_b, torch.zeros_like(q_b), v_b], 0))
        put(f"{dst}.out.weight", sd[f"{prefix}.out.weight"])
        put(f"{dst}.out.bias", sd[f"{prefix}.out.bias"])

    put("enc.conv1.weight", sd["encoder.conv1.weight"].reshape(dims.n_audio_state, -1))
    put("enc.conv1.bias", sd["encoder.conv1.bias"])
    put("enc.conv2.weight", sd["encoder.conv2.weight"].reshape(dims.n_audio_state, -1))
    put("enc.conv2.bias", sd["encoder.conv2.bias"])
    put("enc.pos", sd["encoder.positional_embedding"])
    for i in range(dims.n_audio_layer):
        p = f"encoder.blocks.{i}"
        put(f"enc.{i}.ln1.weight", sd[f"{p}.attn_ln.weight"]); put(f"enc.{i}.ln1.bias", sd[f"{p}.attn_ln.bias"])
        fuse_qkv(f"{p}.attn", f"enc.{i}.attn")
        put(f"enc.{i}.ln2.weight", sd[f"{p}.mlp_ln.weight"]); put(f"enc.{i}.ln2.bias", sd[f"{p}.mlp_ln.bias"])
        put(f"enc.{i}.fc1.weight", sd[f"{p}.mlp.0.weight"]); put(f"enc.{i}.fc1.bias", sd[f"{p}.mlp.0.bias"])
        put(f"enc.{i}.fc2.weight", sd[f"{p}.mlp.2.weight"]); put(f"enc.{i}.fc2.bias", sd[f"{p}.mlp.2.bias"])
    put("enc.ln_post.weight", sd["encoder.ln_post.weight"]); put("enc.ln_post.bias", sd["encoder.ln_post.bias"])
    put("dec.tok_emb", sd["decoder.token_embedding.weight"])
    put("dec.pos", sd["decoder.positional_embedding"])
    ckv_w, ckv_b = [], []
    for i in range(dims.n_text_layer):
        p = f"decoder.blocks.{i}"
        put(f"dec.{i}.ln1.weight", sd[f"{p}.attn_ln.weight"]); put(f"dec.{i}.ln1.bias", sd[f"{p}.attn_ln.bias"])
        fuse_qkv(f"{p}.attn", f"dec.{i}.attn")
        put(f"dec.{i}.lnx.weight", sd[f"{p}.cross_attn_ln.weight"]); put(f"dec.{i}.lnx.bias", sd[f"{p}.cross_attn_ln.bias"])
        put(f"dec.{i}.xq.weight", sd[f"{p}.cross_attn.query.weight"]); put(f"dec.{i}.xq.bias", sd[f"{p}.cross_attn.query.bias"])
        put(f"dec.{i}.xo.weight", sd[f"{p}.cross_attn.out.weight"]); put(f"dec.{i}.xo.bias", sd[f"{p}.cross_attn.out.bias"])
        kb = torch.zeros_like(sd[f"{p}.cross_attn.value.bias"])
        ckv_w += [sd[f"{p}.cross_attn.key.weight"], sd[f"{p}.cross_attn.value.weight"]]
        ckv_b += [kb, sd[f"{p}.cross_attn.value.bias"]]
        put(f"dec.{i}.ln2.weight", sd[f"{p}.mlp_ln.weight"]); put(f"dec.{i}.ln2.bias", sd[f"{p}.mlp_ln.bias"])
        put(f"dec.{i}.fc1.weight", sd[f"{p}.mlp.0.weight"]); put(f"dec.{i}.fc1.bias", sd[f"{p}.mlp.0.bias"])
        put(f"dec.{i}.fc2.weight", sd[f"{p}.mlp.2.weight"]); put(f"dec.{i}.fc2.bias", sd[f"{p}.mlp.2.bias"])
    # Cross K/V of all decoder layers in one projection: rows [layer][k|v][1280].
    put("dec.xkv.weight", torch.cat(ckv_w, 0)); put("dec.xkv.bias", torch.cat(ckv_b, 0))
    put("dec.ln.weight", sd["decoder.ln.weight"]); put("dec.ln.bias", sd["decoder.ln.bias"])
    filters = np.load(Path(whisper.__file__).parent / "assets" / "mel_filters.npz")[f"mel_{dims.n_mels}"]
    put("mel_filters", torch.from_numpy(np.ascontiguousarray(filters, dtype=np.float32)))

    index, blobs, offset = {}, [], 0
    for name, t in tensors.items():
        data = t.numpy().tobytes()
        pad = (-offset) % 256
        offset += pad
        blobs.append((pad, data))
        index[name] = {"dtype": {torch.float16: "f16", torch.float32: "f32"}[t.dtype], "shape": list(t.shape),
                       "offset": offset, "nbytes": len(data)}
        offset += len(data)
    header = json.dumps(index, sort_keys=True).encode()
    with open(out / "whisper.vcw", "wb") as f:
        f.write(b"VCW1" + struct.pack("<Q", len(header)) + header)
        base = f.tell()
        pad0 = (-base) % 256
        f.write(b"\0" * pad0)
        for pad, data in blobs:
            f.write(b"\0" * pad)
            f.write(data)
    # Decode options exactly as transcribe() builds them for the board call (asr/worker.py:134-136).
    opts = DecodingOptions(language="en", task="transcribe", beam_size=5, temperature=0.0, fp16=True,
                           without_timestamps=True, prompt=[])
    model_dev = model  # DecodingTask needs only dims/tokenizer metadata here
    task = DecodingTask(model_dev, opts)
    tok = get_tokenizer(model.is_multilingual, num_languages=model.num_languages, language="en", task="transcribe")
    suppress = next(f for f in task.logit_filters if isinstance(f, SuppressTokens)).suppress_tokens
    blank = next(f for f in task.logit_filters if isinstance(f, SuppressBlank))
    meta = {
        "dims": vars(dims), "initial_tokens": list(task.initial_tokens), "sample_begin": task.sample_begin,
        "sample_len": task.sample_len, "n_ctx": task.n_ctx, "beam_size": 5, "patience": 1.0,
        "eot": tok.eot, "sot": tok.sot, "timestamp_begin": tok.timestamp_begin, "no_speech": tok.no_speech,
        "suppress_tokens": list(suppress), "suppress_blank_tokens": tok.encode(" ") + [tok.eot],
        "logit_filters": [type(f).__name__ for f in task.logit_filters],
        "sequence_ranker": type(task.sequence_ranker).__name__, "length_penalty": opts.length_penalty,
        "checkpoint_sha256": hashlib.sha256(Path(a.checkpoint).read_bytes()).hexdigest(),
        "whisper_version": whisper.__version__, "policy": "fp16 weights, fp32 LayerNorm (board fp16-norm-fp32)",
        "languages": list(whisper.tokenizer.LANGUAGES.keys())[:model.num_languages],
        "sot_sequence_en": list(tok.sot_sequence), "no_timestamps": tok.no_timestamps, "sot_prev": tok.sot_prev,
        "transcribe": tok.transcribe, "translate": tok.translate, "n_text_ctx": dims.n_text_ctx,
    }
    (out / "meta.json").write_text(json.dumps(meta, indent=1, sort_keys=True))
    with open(out / "vocab.bin", "wb") as f:
        n = tok.timestamp_begin
        f.write(struct.pack("<I", n))
        for i in range(n):
            b = tok.encoding.decode_single_token_bytes(i)
            f.write(struct.pack("<I", len(b)) + b)
    print(json.dumps({"tensors": len(index), "bytes": offset, "suppress": len(suppress), "initial": meta["initial_tokens"],
                      "filters": meta["logit_filters"]}))


if __name__ == "__main__":
    main()
