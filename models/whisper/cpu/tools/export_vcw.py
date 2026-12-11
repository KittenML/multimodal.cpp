#!/usr/bin/env python3
"""Export OpenAI Whisper (large-v3-turbo .pt, fp16 storage) to a Multimodal.cpp whisper pack (.vcw).

Format (little endian):
  b"VCWHSP01" | u64 header_len | header (UTF-8 text lines) | zero pad to 64 | data
Header lines:
  dim <name> <int>
  tok <name> <int>               special token ids
  list <name> <n> <ints...>      suppress/blank/initial token lists
  tensor <name> <dtype f16|f32> <ndim> <shape...> <offset> <nbytes>   offset relative to data start
  vocab <offset> <nbytes>        token byte table: n x (u32 len, bytes)
  end
Weights are copied bit-for-bit from the checkpoint (fp16); no rounding happens here, except with
--neg-control-int4 G: Diagnostic INT4 export for precision comparisons. Every decoder linear weight is
round-to-nearest int4 quantised (symmetric, one fp32 scale per group of G input columns, levels -8..7) and stored
back as fp16, which degrades WER by a tunable amount (smaller G = milder).
"""
import argparse
import hashlib
import io
import struct
import sys
from pathlib import Path

import numpy as np
import torch


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pt", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--neg-control-int4", type=int, default=0, metavar="G",
                    help="CTRL-WHISPER negative control: int4 RTN decoder linear weights, group size G (0 = off)")
    ap.add_argument("--neg-bits", type=int, default=4, help="negative control: bits of the RTN grid (4 = -8..7)")
    a = ap.parse_args()
    import whisper
    from whisper.tokenizer import get_tokenizer

    ck = torch.load(a.pt, map_location="cpu", weights_only=False)
    dims = ck["dims"]
    sd = ck["model_state_dict"]
    multilingual = dims["n_vocab"] >= 51865
    num_languages = dims["n_vocab"] - 51765 - int(multilingual)
    tok = get_tokenizer(multilingual, num_languages=num_languages, language="en", task="transcribe")

    lines = []
    for k, v in dims.items():
        lines.append(f"dim {k} {int(v)}")
    specials = dict(eot=tok.eot, sot=tok.sot, sot_prev=tok.sot_prev, sot_lm=tok.sot_lm, no_speech=tok.no_speech,
                    no_timestamps=tok.no_timestamps, timestamp_begin=tok.timestamp_begin,
                    transcribe=tok.transcribe, translate=tok.translate)
    for k, v in specials.items():
        lines.append(f"tok {k} {int(v)}")
    # DecodingTask._get_suppress_tokens with suppress_tokens="-1"
    suppress = list(tok.non_speech_tokens) + [tok.transcribe, tok.translate, tok.sot, tok.sot_prev, tok.sot_lm]
    if tok.no_speech is not None:
        suppress.append(tok.no_speech)
    suppress = sorted(set(suppress))
    blank = tok.encode(" ") + [tok.eot]
    initial = list(tok.sot_sequence_including_notimestamps)
    for name, lst in (("suppress", suppress), ("blank", blank), ("initial_en_transcribe_notimestamps", initial)):
        lines.append(f"list {name} {len(lst)} " + " ".join(str(int(x)) for x in lst))

    data = io.BytesIO()

    def add(name, arr):
        arr = np.ascontiguousarray(arr)
        dt = {np.dtype(np.float16): "f16", np.dtype(np.float32): "f32"}[arr.dtype]
        pad = (-data.tell()) % 64
        data.write(b"\0" * pad)
        off = data.tell()
        b = arr.tobytes()
        data.write(b)
        lines.append(f"tensor {name} {dt} {arr.ndim} " + " ".join(str(s) for s in arr.shape) + f" {off} {len(b)}")

    def rtn_int4(w, g):
        w = w.astype(np.float32)
        o, i = w.shape
        assert i % g == 0, (w.shape, g)
        x = w.reshape(o, i // g, g)
        qmax = 2 ** (a.neg_bits - 1) - 1
        scale = np.abs(x).max(axis=2, keepdims=True) / qmax
        scale[scale == 0] = 1.0
        q = np.clip(np.rint(x / scale), -qmax - 1, qmax)
        return (q * scale).reshape(o, i).astype(np.float16)

    quantised = 0
    stored = {}
    for name, t in sd.items():
        if t.dtype == torch.float16:
            arr = t.numpy()
        elif t.dtype == torch.float32:
            arr = t.numpy()
        else:
            raise SystemExit(f"unexpected dtype {t.dtype} for {name}")
        if (a.neg_control_int4 and name.startswith("decoder.blocks.") and name.endswith(".weight") and arr.ndim == 2
                and ("attn." in name or ".mlp." in name)):
            arr = rtn_int4(arr, a.neg_control_int4)
            quantised += 1
        stored[str(t.dtype)] = stored.get(str(t.dtype), 0) + 1
        add(name, arr)
    # encoder positional embedding is a buffer in the model, not always in the state dict
    if "encoder.positional_embedding" not in sd:
        from whisper.model import sinusoids
        add("encoder.positional_embedding", sinusoids(dims["n_audio_ctx"], dims["n_audio_state"]).numpy().astype(np.float32))
    mel = np.load(Path(whisper.__file__).parent / "assets" / "mel_filters.npz")[f"mel_{dims['n_mels']}"]
    add("mel_filters", mel.astype(np.float32))

    # token byte table
    pad = (-data.tell()) % 64
    data.write(b"\0" * pad)
    voff = data.tell()
    enc = tok.encoding
    nv = enc.n_vocab
    vb = io.BytesIO()
    vb.write(struct.pack("<I", nv))
    for i in range(nv):
        try:
            bts = enc.decode_single_token_bytes(i)
        except Exception:
            bts = b""
        vb.write(struct.pack("<I", len(bts)))
        vb.write(bts)
    data.write(vb.getvalue())
    lines.append(f"vocab {voff} {len(vb.getvalue())}")
    lines.append("end")
    header = ("\n".join(lines) + "\n").encode()
    a.out.parent.mkdir(parents=True, exist_ok=True)
    with open(a.out, "wb") as f:
        f.write(b"VCWHSP01")
        f.write(struct.pack("<Q", len(header)))
        f.write(header)
        pos = 16 + len(header)
        f.write(b"\0" * ((-pos) % 64))
        f.write(data.getvalue())
    h = hashlib.sha256(a.out.read_bytes()).hexdigest()
    print({"out": str(a.out), "sha256": h, "tensors": len(sd), "stored_dtypes": stored, "suppress": len(suppress),
           "blank": blank, "initial": initial, "n_vocab_tokenizer": nv,
           "neg_control_int4_group": a.neg_control_int4, "neg_bits": a.neg_bits, "quantised_tensors": quantised})


if __name__ == "__main__":
    sys.exit(main())
