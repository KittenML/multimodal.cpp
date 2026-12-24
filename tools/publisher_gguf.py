#!/usr/bin/env python3
"""Write an audio.cpp GGUF from a publisher checkpoint at one weight type.

    publisher_gguf.py turbo  --assets DIR --type TYPE --output FILE   DIR = ResembleAI/chatterbox-turbo snapshot
    publisher_gguf.py turbo-clone --assets DIR --type orig --output FILE  the same snapshot: the encoders voice cloning needs
    publisher_gguf.py breeze --assets DIR --type TYPE --output FILE   DIR = BreezeBlue/Breeze-TTS-2 snapshot
    publisher_gguf.py qwen3tts --assets DIR --type TYPE --output FILE DIR = Qwen/Qwen3-TTS-12Hz-0.6B-Base or -CustomVoice snapshot

The published audio.cpp GGUFs stop at Q8_0 (Turbo) or hold the audio tokenizer at F16 (Breeze), so an F32 or BF16 file
retyped from them carries rounded values. This tool stages the publisher's own tensors (F32; BF16 sources are widened,
which is exact) and runs audio.cpp's `audiocpp_gguf` on them, the converter that wrote the published files.
TYPE is orig (keeps the staged F32), bf16, f16, q8_0 or q4_k. Needs numpy, safetensors and, for Turbo, torch.
turbo-clone needs no --model-spec; its file sits next to the Turbo GGUF of any precision, so T3 and S3Gen are not repeated.
"""
import argparse
import json
import re
import subprocess
import sys
from pathlib import Path

import numpy as np
from safetensors import safe_open
from safetensors.numpy import save_file

TURBO_T3 = {"ln_1": "attn_norm", "attn.c_attn": "attn_qkv", "attn.c_proj": "attn_output", "ln_2": "ffn_norm",
            "mlp.c_fc": "ffn_fc", "mlp.c_proj": "ffn_proj"}
TURBO_CONV1D = {"attn_qkv", "attn_output", "ffn_fc", "ffn_proj"}  # GPT-2 Conv1D stores [in, out]; the pack wants [out, in]


def tensors(path):
    """Every tensor of one safetensors file as float32 (BF16 widens exactly), integers kept."""
    out = {}
    with safe_open(str(path), "pt") as handle:
        for name in handle.keys():
            value = handle.get_tensor(name)
            out[name] = np.ascontiguousarray(value.float().numpy() if value.is_floating_point() else value.numpy())
    return out


def turbo_t3(source):
    """GPT-2 names and layout of the llama.cpp T3 GGUF that audio.cpp's Turbo loader reads."""
    out = {}
    for name, value in source.items():
        if name == "tfmr.wte.weight":
            continue  # the Turbo T3 embeds text with text_emb; the published GGUF drops wte
        match = re.fullmatch(r"tfmr\.h\.(\d+)\.(.+)\.(weight|bias)", name)
        if match:
            layer, part, kind = match.groups()
            target = TURBO_T3[part]
            if kind == "weight" and target in TURBO_CONV1D:
                value = value.T
            out[f"blk.{layer}.{target}.{kind}"] = np.ascontiguousarray(value)
        elif name.startswith("tfmr.ln_f."):
            out["output_norm." + name.rsplit(".", 1)[1]] = value
        elif name == "tfmr.wpe.weight":
            out["wpe.weight"] = value
        elif name.startswith("cond_enc.spkr_enc."):
            out["cond.spkr_enc." + name.rsplit(".", 1)[1]] = value
        elif name.split(".")[0] in ("speech_emb", "speech_head", "text_emb", "text_head"):
            out[name] = value
        else:
            raise KeyError(f"unexpected T3 tensor {name}")
    return out


def turbo_s3gen(source):
    """flow.* as is; mel2wav.* becomes v.* with the weight-norm pairs folded (w = g * v / |v| per output row)."""
    out = {}
    for name, value in source.items():
        if name.startswith("flow."):
            out[name] = value
        elif name.startswith("mel2wav."):
            out["v." + name[len("mel2wav."):]] = value
    folded = {}
    for name in list(out):
        if name.endswith(".parametrizations.weight.original0"):
            base = name[: -len(".parametrizations.weight.original0")]
            gain, direction = out.pop(name), out.pop(base + ".parametrizations.weight.original1")
            norm = np.sqrt((direction.astype(np.float64) ** 2).reshape(direction.shape[0], -1).sum(1))
            scale = gain.reshape(-1).astype(np.float64) / norm
            folded[base + ".weight"] = (direction * scale.reshape(-1, *[1] * (direction.ndim - 1))).astype(np.float32)
    out.update(folded)
    assert not any(v.dtype == np.int64 for v in out.values()), "unexpected integer tensor in S3Gen"
    return out


def turbo_clone_encoders(ve, s3gen):
    """The voice encoder, and the speech tokenizer and speaker encoder stored inside the S3Gen checkpoint, under the
    names audio.cpp's Chatterbox encoders read. Batch counters and the tokenizer's mel tables are not read."""
    out = dict(ve)
    out.update({name: value for name, value in s3gen.items()
                if name.startswith(("tokenizer.encoder.", "tokenizer.quantizer.", "speaker_encoder."))
                and not name.endswith(".num_batches_tracked")})
    assert not any(v.dtype == np.int64 for v in out.values()), "unexpected integer tensor in the clone encoders"
    return out


def turbo_clone(args, staging):
    assets = Path(args.assets)
    save_file(turbo_clone_encoders(tensors(assets / "ve.safetensors"), tensors(assets / "s3gen_meanflow.safetensors")),
              staging / "clone.safetensors")
    return ["--input", str(staging / "clone.safetensors"), "--allow-missing-model-spec", "--no-sidecars"], staging


def turbo_conds(path):
    import torch
    conds = torch.load(path, map_location="cpu", weights_only=True)
    t3, gen = ({k: v.detach() if hasattr(v, "detach") else v for k, v in conds[part].items()} for part in ("t3", "gen"))
    return {key: np.ascontiguousarray(value) for key, value in {  # safetensors writes the buffer, so strides must be C order
        "gen.embedding": gen["embedding"].float().numpy().reshape(-1),
        "gen.prompt_feat": gen["prompt_feat"].float().numpy().reshape(-1, gen["prompt_feat"].shape[-1]),
        "gen.prompt_token": gen["prompt_token"].numpy().astype(np.int32).reshape(-1),
        "t3.speaker_emb": t3["speaker_emb"].float().numpy().reshape(-1),
        "t3.speech_prompt_tokens": t3["cond_prompt_speech_tokens"].numpy().astype(np.int32).reshape(-1),
    }.items()}


def turbo_tokenizer(assets, staging):
    """Vocab, merges and the trailing [tag] special tokens, split the way audio.cpp's repack script writes them."""
    vocab = json.loads((assets / "vocab.json").read_text(encoding="utf-8"))
    added = json.loads((assets / "added_tokens.json").read_text(encoding="utf-8"))
    tokens = [None] * (max(max(vocab.values()), max(added.values())) + 1)
    for token, index in {**vocab, **added}.items():
        tokens[index] = token
    assert None not in tokens, "token ids are not contiguous"
    merges = [line for line in (assets / "merges.txt").read_text(encoding="utf-8").splitlines()
              if line and not line.startswith("#version")]
    start = len(tokens)
    while start > 0 and len(tokens[start - 1]) >= 3 and tokens[start - 1].startswith("[") and tokens[start - 1].endswith("]"):
        start -= 1
    plain = {token: index for index, token in enumerate(tokens) if index < start}
    (staging / "chatterbox_turbo_vocab.json").write_text(json.dumps(plain, ensure_ascii=False), encoding="utf-8")
    (staging / "chatterbox_turbo_merges.txt").write_text("".join(m + "\n" for m in merges), encoding="utf-8")
    special = [{"token": tokens[i], "id": i} for i in range(start, len(tokens))]
    (staging / "chatterbox_turbo_special_tokens.json").write_text(json.dumps(special, ensure_ascii=False, indent=2),
                                                                  encoding="utf-8")


def turbo(args, staging):
    assets = Path(args.assets)
    save_file(turbo_t3(tensors(assets / "t3_turbo_v1.safetensors")), staging / "t3.safetensors")
    save_file(turbo_conds(assets / "conds.pt"), staging / "conds.safetensors")
    save_file(turbo_s3gen(tensors(assets / "s3gen_meanflow.safetensors")), staging / "s3gen.safetensors")
    turbo_tokenizer(assets, staging)
    return ["--input", f"t3={staging / 't3.safetensors'}", "--input", f"conds={staging / 'conds.safetensors'}",
            "--input", f"s3gen={staging / 's3gen.safetensors'}", "--family", "chatterbox_turbo",
            "--keep-type", "conds/gen.prompt_token=orig", "--keep-type", "conds/t3.speech_prompt_tokens=orig"], staging


def breeze(args, staging):
    """The publisher's two shards plus the audio tokenizer (its tensors take the `codec_model.` prefix the loader reads),
    behind one shard index. F32 output widens every tensor first (BF16 to F32 is exact); other types pass them on."""
    import os
    import shutil
    from safetensors.torch import save_file as save_torch
    assets = Path(args.assets)
    stage = staging / "breeze"
    (stage / "audio_tokenizer").mkdir(parents=True, exist_ok=True)
    for name in ("config.json", "tokenizer.json", "tokenizer_config.json", "audio_tokenizer/config.json"):
        shutil.copyfile(assets / name, stage / name)  # copies, because the converter does not follow symlinks
    index = json.loads((assets / "model.safetensors.index.json").read_text(encoding="utf-8"))
    for shard in sorted(set(index["weight_map"].values())):
        if args.type == "orig":
            with safe_open(str(assets / shard), "pt") as handle:
                save_torch({n: (t.float() if t.is_floating_point() else t).contiguous()
                            for n, t in ((n, handle.get_tensor(n)) for n in handle.keys())}, str(stage / shard))
        else:
            try:
                os.link(os.path.realpath(assets / shard), stage / shard)
            except OSError:  # another filesystem
                shutil.copyfile(assets / shard, stage / shard)
    codec = {}
    with safe_open(str(assets / "audio_tokenizer/model.safetensors"), "pt") as handle:
        for name in handle.keys():
            codec["codec_model." + name] = handle.get_tensor(name).float().contiguous()
    save_torch(codec, str(stage / "codec_model.safetensors"))
    index["weight_map"].update({name: "codec_model.safetensors" for name in codec})
    (stage / "model.safetensors.index.json").write_text(json.dumps(index), encoding="utf-8")
    return ["--input", f"model={stage / 'model.safetensors.index.json'}", "--family", "breeze_tts"], stage


def qwen3tts(args, staging):
    """The publisher's talker and speech-tokenizer safetensors with their sidecars. F32 output widens them first
    (BF16 to F32 is exact); the other types go straight to the writer, which reads the publisher layout."""
    import shutil
    from safetensors.torch import save_file as save_torch
    assets = Path(args.assets)
    stage = staging / "qwen3tts"
    (stage / "speech_tokenizer").mkdir(parents=True, exist_ok=True)
    for name in ("config.json", "generation_config.json", "tokenizer_config.json", "vocab.json", "merges.txt",
                 "speech_tokenizer/config.json"):
        shutil.copyfile(assets / name, stage / name)
    for name in ("model.safetensors", "speech_tokenizer/model.safetensors"):
        if args.type == "orig":
            with safe_open(str(assets / name), "pt") as handle:
                save_torch({n: (t.float() if t.is_floating_point() else t).contiguous()
                            for n, t in ((n, handle.get_tensor(n)) for n in handle.keys())}, str(stage / name))
        else:
            shutil.copyfile(assets / name, stage / name)
    return ["--input", f"model_weights={stage / 'model.safetensors'}",
            "--input", f"speech_tokenizer_weights={stage / 'speech_tokenizer/model.safetensors'}",
            "--family", "qwen3_tts"], stage


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("model", choices=("turbo", "turbo-clone", "breeze", "qwen3tts"))
    parser.add_argument("--assets", required=True, type=Path, help="publisher snapshot directory")
    parser.add_argument("--type", required=True, choices=("orig", "bf16", "f16", "q8_0", "q4_k"))
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--converter", required=True, type=Path, help="audiocpp_gguf from the ggml-tts SDK (bin/)")
    parser.add_argument("--model-spec", type=Path, help="model_specs/<family>.json (SDK share/model_specs)")
    parser.add_argument("--work-dir", required=True, type=Path, help="scratch directory for the staged safetensors")
    args = parser.parse_args()
    if args.model != "turbo-clone" and not args.model_spec:
        parser.error(f"--model-spec is required for {args.model}")
    staging = args.work_dir
    staging.mkdir(parents=True, exist_ok=True)
    modes = {"turbo": turbo, "turbo-clone": turbo_clone, "breeze": breeze, "qwen3tts": qwen3tts}
    inputs, root = modes[args.model](args, staging)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    command = [str(args.converter), *inputs, "--root", str(root), "--output", str(args.output), "--type", args.type,
               *(("--model-spec", str(args.model_spec)) if args.model_spec else ()), "--overwrite"]
    print(" ".join(command), file=sys.stderr)
    subprocess.run(command, check=True)


if __name__ == "__main__":
    main()
