#!/usr/bin/env python3
"""ResembleAI/chatterbox (MIT) -> the one GGUF models/chatterbox reads, per variant and precision.

    python convert_chatterbox_gguf.py --weights DIR --variant english|multilingual-v3|multilingual-v2 \
        --precision f32|f16|bf16|q8_0 --out DIR

DIR holds the publisher's files at a pinned revision (ve.safetensors, t3_cfg.safetensors or t3_mtl23ls_v*.safetensors,
s3gen.safetensors, conds.pt, the tokenizer JSON and, for multilingual, Cangjie5_TC.json). Needs torch, gguf,
safetensors, numpy, librosa, regex and resemble-perth (all but gguf and regex come with chatterbox-tts).

Layout: ggml's ne is the reverse of numpy's shape. Linear weights [out, in]; conv weights [k, out, in] so each tap is
a matrix; transposed convs are rearranged to polyphase convs (see polyphase); batch norms become a scale and a shift.
Precisions match audio.cpp's GGUF mix: f16 and bf16 store every matrix and conv in F16 or BF16; q8_0 stores matrices
in Q8_0 where the row is a multiple of 32 and convolutions in F16; 1-D tensors stay F32.
"""
import argparse
import json
import math
import sys
import unicodedata
from pathlib import Path

import gguf
import numpy as np
import torch
from safetensors.torch import load_file

REVISION = "5bb1f6ee58e50c3b8d408bc82a6d3740c2db6e18"
T3_FILES = {"english": "t3_cfg.safetensors", "multilingual-v3": "t3_mtl23ls_v3.safetensors",
            "multilingual-v2": "t3_mtl23ls_v2.safetensors"}
S3_PREFIXES = [("flow.decoder.estimator.", "est."), ("flow.encoder.", "enc."), ("mel2wav.", "voc."),
               ("speaker_encoder.", "spk."), ("tokenizer.", "tok.")]


def npy(t):
    return t.detach().to(torch.float32).numpy()


def fuse_weight_norm(state):
    out = {}
    for name, value in state.items():
        if name.endswith(".parametrizations.weight.original1"):
            continue
        if name.endswith(".parametrizations.weight.original0"):
            base = name[: -len(".parametrizations.weight.original0")]
            v = state[base + ".parametrizations.weight.original1"].double()
            norm = v.flatten(1).norm(dim=1).reshape(value.shape)
            out[base + ".weight"] = (value.double() * v / norm).float()
        else:
            out[name] = value
    return out


def polyphase(weight, stride):
    """ConvTranspose1d weight [in, out, k] -> the taps of a convolution [m, stride*out, in] whose output, reshaped to
    [out, stride*t], equals the transposed convolution (before its padding is cut off). Tap j holds the
    weights of input x[q - (M-1-j)] for output phase r: w[r + (M-1-j)*stride]."""
    cin, cout, k = weight.shape
    taps = -(-k // stride)
    out = np.zeros((taps, stride * cout, cin), np.float32)
    for j in range(taps):
        m = taps - 1 - j
        for r in range(stride):
            index = r + m * stride
            if index < k:
                out[j, r * cout: (r + 1) * cout, :] = weight[:, :, index].T
    return out


def t3_tensors(weights, variant):
    state = load_file(weights / T3_FILES[variant])
    out = {}
    for name, value in state.items():
        if name in ("tfmr.embed_tokens.weight", "text_head.weight"):
            continue  # the publisher's inference never reads them
        a = npy(value)
        if name == "cond_enc.perceiver.pre_attention_query":
            a = a[0]
        if name == "cond_enc.emotion_adv_fc.weight":
            a = a[:, 0]
        out["t3." + name] = a
    # Llama 3 RoPE scaling (transformers _compute_llama3_parameters), as the divisor ggml applies per frequency.
    base, factor, low, high, context, dim = 500000.0, 8.0, 1.0, 4.0, 8192.0, 64
    inv = 1.0 / (base ** (np.arange(0, dim, 2, dtype=np.float32) / np.float32(dim)))
    wavelen = 2 * math.pi / inv
    scaled = np.where(wavelen > context / low, inv / factor, inv)
    smooth = (context / wavelen - low) / (high - low)
    medium = ~(wavelen < context / high) & ~(wavelen > context / low)
    scaled = np.where(medium, (1 - smooth) * scaled / factor + smooth * scaled, scaled)
    out["t3.rope_freqs"] = (inv / scaled).astype(np.float32)
    return out


def s3_tensors(weights):
    state = fuse_weight_norm(load_file(weights / "s3gen.safetensors"))
    out = {}
    for name, value in state.items():
        if name.endswith("num_batches_tracked") or name == "tokenizer._mel_filters" or name == "tokenizer.window":
            continue
        short = name
        for old, new in S3_PREFIXES:
            if short.startswith(old):
                short = new + short[len(old):]
                break
        if short.endswith(".running_var"):
            continue
        if short.endswith(".running_mean"):  # batch norm -> y = x * scale + shift
            base = name[: -len(".running_mean")]
            mean, var = npy(state[base + ".running_mean"]), npy(state[base + ".running_var"])
            gamma = npy(state[base + ".weight"]) if base + ".weight" in state else np.ones_like(mean)
            beta = npy(state[base + ".bias"]) if base + ".bias" in state else np.zeros_like(mean)
            scale = gamma / np.sqrt(var + 1e-5)
            prefix = short[: -len(".running_mean")]
            out[prefix + ".scale"] = scale.astype(np.float32)
            out[prefix + ".shift"] = (beta - mean * scale).astype(np.float32)
            continue
        if name.startswith("speaker_encoder.") and name.rsplit(".", 1)[0] + ".running_mean" in state:
            continue  # this batch norm's weight and bias are in scale and shift
        a = npy(value)
        if ".activations" in short and short.endswith(".alpha"):
            out[short[: -len(".alpha")] + ".inv_alpha"] = 1.0 / (a + 1e-9)
        if short.startswith("voc.ups.") and short.endswith(".weight"):
            a = polyphase(a, (8, 5, 3)[int(short.split(".")[2])])
        elif a.ndim == 3 and not short.endswith("pre_attention_query"):  # Conv1d [out, in, k]
            a = a[:, :, 0] if a.shape[2] == 1 else np.ascontiguousarray(a.transpose(2, 0, 1))
        out[short] = a
    return out


def ve_tensors(weights):
    return {"ve." + k: npy(v) for k, v in load_file(weights / "ve.safetensors").items() if not k.startswith("similarity")}


def builtin_voice(weights):
    c = torch.load(weights / "conds.pt", map_location="cpu", weights_only=True)
    t3, gen = c["t3"], c["gen"]
    return {"conds.speaker_emb": npy(t3["speaker_emb"])[0],
            "conds.cond_tokens": t3["cond_prompt_speech_tokens"][0].numpy().astype(np.int32),
            "conds.prompt_token": gen["prompt_token"][0].numpy().astype(np.int32),
            "conds.prompt_feat": npy(gen["prompt_feat"])[0],  # [frames, 80]
            "conds.embedding": npy(gen["embedding"])[0]}


def mel_filters():
    import librosa
    f = librosa.filters.mel
    return {"fe.mel_24k": f(sr=24000, n_fft=1920, n_mels=80, fmin=0, fmax=8000).astype(np.float32),
            "fe.mel_16k_tok": f(sr=16000, n_fft=400, n_mels=128).astype(np.float32),
            "fe.mel_16k_ve": f(sr=16000, n_fft=400, n_mels=40, fmin=0, fmax=8000).astype(np.float32)}


def unicode_tables():
    """What the publisher's text path asks Python and HF tokenizers about a character, for every code point."""
    import regex
    word = regex.compile(r"[\p{Alphabetic}\p{M}\p{Nd}\p{Pc}\p{Join_Control}]")  # \w in HF's Whitespace split
    space = regex.compile(r"\s")

    def ranges(test):
        out, start = [], None
        for cp in range(0x110001):
            hit = cp < 0x110000 and test(chr(cp))
            if hit and start is None:
                start = cp
            elif not hit and start is not None:
                out.append((start, cp - 1))
                start = None
        return np.array(out, np.int32)

    tensors = {"text.word": ranges(lambda c: word.match(c) is not None),
               "text.space": ranges(lambda c: space.match(c) is not None),
               "text.pyspace": ranges(str.isspace), "text.lo": ranges(lambda c: unicodedata.category(c) == "Lo")}
    maps = {"lower": str.lower, "upper": str.upper,
            "nfkd": lambda c: unicodedata.normalize("NFKD", c)}
    for key, fn in maps.items():
        cps, offsets, data = [], [0], []
        for cp in range(0x110000):
            if 0xD800 <= cp < 0xE000 or (key == "nfkd" and 0xAC00 <= cp < 0xD7A4):
                continue  # Hangul syllables decompose by arithmetic
            c = chr(cp)
            if key == "upper" and not c.islower():
                continue  # the publisher upper-cases only a lower-case first character
            out = fn(c)
            if out != c:
                cps.append(cp)
                data.extend(map(ord, out))
                offsets.append(len(data))
        tensors[f"text.{key}_cp"] = np.array(cps, np.int32)
        tensors[f"text.{key}_off"] = np.array(offsets, np.int32)
        tensors[f"text.{key}_data"] = np.array(data, np.int32)
    marks = [(cp, unicodedata.combining(chr(cp))) for cp in range(0x110000) if unicodedata.combining(chr(cp))]
    tensors["text.ccc"] = np.array(marks, np.int32)
    return tensors


def cangjie(weights):
    """word -> code + its index among the words sharing the code, as the publisher's ChineseCangjieConverter."""
    word2code, code2words = {}, {}
    for entry in json.loads((weights / "Cangjie5_TC.json").read_text(encoding="utf-8")):
        word, code = entry.split("\t")[:2]
        word2code[word] = code
        code2words.setdefault(code, []).append(word)
    items = []
    for word, code in word2code.items():
        if len(word) == 1:
            index = code2words[code].index(word)
            items.append((ord(word), code + (str(index) if index else "")))
    items.sort()
    return np.array([cp for cp, _ in items], np.int32), [c for _, c in items]


def stored(name, array, precision):
    """(values, ggml type) for one tensor at this precision."""
    if array.dtype == np.int32:
        return array, gguf.GGMLQuantizationType.I32
    array = np.ascontiguousarray(array.astype(np.float32))
    keep = array.ndim < 2 or name.startswith(("fe.", "conds.", "perth.")) or name.endswith(("pos_bias_u", "pos_bias_v"))
    if precision == "f32" or keep:
        return array, gguf.GGMLQuantizationType.F32
    if precision == "q8_0" and array.ndim == 2 and array.shape[1] % 32 == 0 and name != "t3.cond_enc.perceiver.pre_attention_query":
        return gguf.quants.quantize(array, gguf.GGMLQuantizationType.Q8_0), gguf.GGMLQuantizationType.Q8_0
    if precision == "bf16":
        return gguf.quants.quantize(array, gguf.GGMLQuantizationType.BF16), gguf.GGMLQuantizationType.BF16
    return array.astype(np.float16), gguf.GGMLQuantizationType.F16


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", type=Path, required=True)
    ap.add_argument("--variant", choices=sorted(T3_FILES), required=True)
    ap.add_argument("--precision", choices=["f32", "f16", "bf16", "q8_0"], default="f32")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    weights, multilingual = args.weights, args.variant != "english"

    tensors = {}
    for part in (t3_tensors(weights, args.variant), s3_tensors(weights), ve_tensors(weights), builtin_voice(weights),
                 mel_filters(), unicode_tables()):
        tensors.update(part)
    # The publisher watermarks every output (PerthImplicitWatermarker); models/ggml_tts/perth.cc reads these.
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "models" / "ggml_tts" / "tools"))
    from turbo_gguf_perth import perth_tensors
    perth, perth_meta = perth_tensors()
    tensors.update(perth)

    vocab_file = weights / ("grapheme_mtl_merged_expanded_v1.json" if multilingual else "tokenizer.json")
    tok = json.loads(vocab_file.read_text(encoding="utf-8"))
    model = tok["model"]
    assert model["type"] == "BPE" and tok["pre_tokenizer"] == {"type": "Whitespace"} and not tok["normalizer"]
    vocab = [t for t, _ in sorted(model["vocab"].items(), key=lambda kv: kv[1])]
    assert [model["vocab"][t] for t in vocab] == list(range(len(vocab)))
    merges = [m if isinstance(m, str) else " ".join(m) for m in model["merges"]]

    stem = {"english": "chatterbox", "multilingual-v3": "chatterbox-multilingual",
            "multilingual-v2": "chatterbox-multilingual-v2"}[args.variant]
    args.out.mkdir(parents=True, exist_ok=True)
    path = args.out / f"{stem}-{args.precision}.gguf"
    w = gguf.GGUFWriter(str(path), "chatterbox")
    w.add_string("general.name", stem)
    w.add_string("general.license", "mit")
    w.add_string("chatterbox.variant", args.variant)
    w.add_string("chatterbox.precision", args.precision)
    w.add_string("chatterbox.revision", REVISION)
    w.add_array("tokenizer.ggml.tokens", vocab)
    w.add_array("tokenizer.ggml.merges", merges)
    w.add_array("tokenizer.added.tokens", [t["content"] for t in tok["added_tokens"]])
    w.add_array("tokenizer.added.ids", [t["id"] for t in tok["added_tokens"]])
    if multilingual:
        cps, codes = cangjie(weights)
        tensors["text.cangjie_cp"] = cps
        w.add_array("chatterbox.cangjie", codes)
    w.add_string("voicecpp.perth", json.dumps(perth_meta))
    for name, array in tensors.items():
        if name.startswith("perth.") and array.dtype == np.int32:
            w.add_tensor(name, array)
            continue
        data, kind = stored(name, array, args.precision)
        assert len(name) < 64, name
        if kind in (gguf.GGMLQuantizationType.Q8_0, gguf.GGMLQuantizationType.BF16):
            w.add_tensor(name, data, raw_dtype=kind)
        else:
            w.add_tensor(name, data)
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()
    print(path, path.stat().st_size, "bytes", len(tensors), "tensors")


if __name__ == "__main__":
    main()
