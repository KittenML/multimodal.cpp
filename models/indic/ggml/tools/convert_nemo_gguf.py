#!/usr/bin/env python3
"""Convert AI4Bharat's public IndicConformer 600M NeMo archive to the one GGUF file the `ggml` backend reads.

usage: convert_nemo_gguf.py CHECKPOINT.nemo OUT.gguf

Offline tool (torch, numpy, pyyaml, gguf); no NeMo import. Every tensor is FP32. Layout follows ggml (ne[0] is the
last numpy axis): a Linear weight [out, in] is stored as is. Encoder tensor names follow speech.cpp's FastConformer
layout (reference/fastconformer/convert.py, MIT); the batch norm of each convolution module is folded into its
depthwise convolution, as speech.cpp and the publisher's ONNX export do. The multilingual CTC head keeps all 5633
classes; a language uses classes [i*256, i*256+256) and the blank (5632), i = its index in indic.languages (the
joint's language_keys). The RNNT joint has one 257-class output layer per language (blank last); the prediction
network embeds those language-local ids (5633 rows, as the checkpoint stores them). The NeMo filterbank constants are stored as the
VCFBANK1 blob the C++ frontend parses (same bytes as models/indic/cpu/tools/export_public_nemo.py).
"""
import argparse
import hashlib
import io
import math
import struct
import tarfile

import numpy as np
import torch
import yaml
from gguf import GGUFValueType, GGUFWriter

ap = argparse.ArgumentParser(description=__doc__)
ap.add_argument("checkpoint")
ap.add_argument("output")
a = ap.parse_args()

digest = hashlib.sha256()
with open(a.checkpoint, "rb") as f:
    for block in iter(lambda: f.read(1 << 24), b""):
        digest.update(block)

with tarfile.open(a.checkpoint, "r:*") as tar:
    members = {m.name.split("/")[-1]: m for m in tar.getmembers() if m.isfile()}
    cfg = yaml.safe_load(tar.extractfile(members["model_config.yaml"]).read())
    sd = torch.load(io.BytesIO(tar.extractfile(members["model_weights.ckpt"]).read()), map_location="cpu", weights_only=False)
sd = {k: v.float().numpy() for k, v in sd.items() if torch.is_tensor(v) and v.is_floating_point()}

enc, pre = cfg["encoder"], cfg["preprocessor"]
langs = list(cfg["joint"]["language_keys"])
vocab = list(cfg["aux_ctc"]["decoder"]["vocabulary"])
assert vocab == list(cfg["joint"]["vocabulary"]) and len(vocab) == 256 * len(langs) == 5632
assert enc["subsampling"] == "dw_striding" and enc["self_attention_model"] == "rel_pos" and enc["conv_norm_type"] == "batch_norm"
assert list(enc["att_context_size"]) == [-1, -1] and enc["subsampling_factor"] == 8 and enc["xscaling"]
assert pre["normalize"] == "per_feature" and pre["n_fft"] == 512 and pre["features"] == 80 and pre.get("pad_to", 0) == 0
assert cfg["decoder"]["multisoftmax"] and cfg["aux_ctc"]["decoder"]["multisoftmax"]
d, nl, nh = int(enc["d_model"]), int(enc["n_layers"]), int(enc["n_heads"])

w = GGUFWriter(a.output, "indic-conformer")
w.add_string("indic.checkpoint_sha256", digest.hexdigest())
w.add_key_value("indic.languages", langs, GGUFValueType.ARRAY, sub_type=GGUFValueType.STRING)
for i, lang in enumerate(langs):
    # blank last, as vc_pack/vocab_<lang>.txt
    w.add_key_value(f"indic.vocab.{lang}", vocab[i * 256:(i + 1) * 256] + ["<blank>"], GGUFValueType.ARRAY,
                    sub_type=GGUFValueType.STRING)
w.add_uint32("indic.encoder.d_model", d)
w.add_uint32("indic.encoder.layers", nl)
w.add_uint32("indic.encoder.heads", nh)
w.add_uint32("indic.encoder.conv_kernel", int(enc["conv_kernel_size"]))
w.add_uint32("indic.encoder.subsampling_factor", int(enc["subsampling_factor"]))
w.add_float32("indic.encoder.xscale", math.sqrt(d))
w.add_float32("indic.encoder.norm_eps", 1e-5)
w.add_float32("indic.encoder.pos_base", 10000.0)
w.add_float32("indic.encoder.ff_factor", 0.5)
w.add_uint32("indic.rnnt.pred_hidden", int(cfg["decoder"]["prednet"]["pred_hidden"]))
w.add_uint32("indic.rnnt.layers", int(cfg["decoder"]["prednet"]["pred_rnn_layers"]))
w.add_uint32("indic.rnnt.max_symbols", int(cfg["decoding"]["greedy"]["max_symbols"]))


def add(name, x, dtype=np.float32):
    w.add_tensor(name, np.ascontiguousarray(x, dtype=dtype))


# Frontend: FilterbankFeatures' buffers (window, mel matrix) and NeMo's defaults (preemph 0.97, guard 2**-24).
window, fb = sd["preprocessor.featurizer.window"], sd["preprocessor.featurizer.fb"].reshape(80, 257)
assert window.shape == (400,)
blob = b"VCFBANK1" + struct.pack("<6i4f", 512, 160, 400, 80, 0, 1, 0.97, 2.0 ** -24, 0.0, 1e-5)
blob += np.pad(window.astype("<f4"), (56, 56)).tobytes() + fb.astype("<f4").tobytes()
add("frontend.fbank_bin", np.frombuffer(blob, dtype=np.int8), np.int8)

s = "encoder.pre_encode."
add("sub.conv.0.weight", sd[s + "conv.0.weight"])
add("sub.conv.0.bias", sd[s + "conv.0.bias"])
for i in (1, 2):
    dw, pw = 3 * i - 1, 3 * i
    add(f"sub.conv.{i}.dw.weight", sd[s + f"conv.{dw}.weight"])
    add(f"sub.conv.{i}.dw.bias", sd[s + f"conv.{dw}.bias"])
    add(f"sub.conv.{i}.pw.weight", sd[s + f"conv.{pw}.weight"][:, :, 0, 0])
    add(f"sub.conv.{i}.pw.bias", sd[s + f"conv.{pw}.bias"])
add("sub.out.weight", sd[s + "out.weight"])
add("sub.out.bias", sd[s + "out.bias"])

for l in range(nl):
    p, o = f"encoder.layers.{l}.", f"blk.{l}."

    def lin(src, dst, bias=True):
        add(dst + ".weight", sd[p + src + ".weight"])
        if bias:
            add(dst + ".bias", sd[p + src + ".bias"])

    for ff in ("1", "2"):
        lin(f"norm_feed_forward{ff}", o + f"ff{ff}_norm")
        lin(f"feed_forward{ff}.linear1", o + f"ff{ff}_up")
        lin(f"feed_forward{ff}.linear2", o + f"ff{ff}_down")
    lin("norm_self_att", o + "attn_norm")
    for x in ("q", "k", "v", "out"):
        lin(f"self_attn.linear_{x}", o + f"attn_{x}")
    lin("self_attn.linear_pos", o + "attn_pos", bias=False)
    add(o + "attn_pos_bias_u", sd[p + "self_attn.pos_bias_u"])
    add(o + "attn_pos_bias_v", sd[p + "self_attn.pos_bias_v"])
    lin("norm_conv", o + "conv_norm")
    pw1, pw1b = sd[p + "conv.pointwise_conv1.weight"][:, :, 0], sd[p + "conv.pointwise_conv1.bias"]
    add(o + "conv_pw1_a.weight", pw1[:d])
    add(o + "conv_pw1_a.bias", pw1b[:d])
    add(o + "conv_pw1_gate.weight", pw1[d:])
    add(o + "conv_pw1_gate.bias", pw1b[d:])
    bn = p + "conv.batch_norm."
    scale = sd[bn + "weight"] / np.sqrt(sd[bn + "running_var"] + 1e-5)
    add(o + "conv_dw.weight", sd[p + "conv.depthwise_conv.weight"][:, 0, :] * scale[:, None])
    add(o + "conv_dw.bias", (sd[p + "conv.depthwise_conv.bias"] - sd[bn + "running_mean"]) * scale + sd[bn + "bias"])
    add(o + "conv_pw2.weight", sd[p + "conv.pointwise_conv2.weight"][:, :, 0])  # Conv1d [out, in, 1]
    add(o + "conv_pw2.bias", sd[p + "conv.pointwise_conv2.bias"])
    lin("norm_out", o + "out_norm")

ctc_w = sd["ctc_decoder.decoder_layers.0.weight"]
add("ctc.weight", ctc_w[:, :, 0] if ctc_w.ndim == 3 else ctc_w)
add("ctc.bias", sd["ctc_decoder.decoder_layers.0.bias"])
add("pred.embed.weight", sd["decoder.prediction.embed.weight"])
for l in range(int(cfg["decoder"]["prednet"]["pred_rnn_layers"])):
    r = "decoder.prediction.dec_rnn.lstm."
    add(f"pred.lstm.{l}.ih.weight", sd[r + f"weight_ih_l{l}"])
    add(f"pred.lstm.{l}.hh.weight", sd[r + f"weight_hh_l{l}"])
    add(f"pred.lstm.{l}.bias", sd[r + f"bias_ih_l{l}"] + sd[r + f"bias_hh_l{l}"])
for x in ("enc", "pred"):
    add(f"joint.{x}.weight", sd[f"joint.{x}.weight"])
    add(f"joint.{x}.bias", sd[f"joint.{x}.bias"])
for lang in langs:  # the joint's output layer is per language: [257, 640], blank last
    add(f"joint.out.{lang}.weight", sd[f"joint.joint_net.2.{lang}.weight"])
    add(f"joint.out.{lang}.bias", sd[f"joint.joint_net.2.{lang}.bias"])

w.write_header_to_file()
w.write_kv_data_to_file()
w.write_tensors_to_file()
w.close()
print(f"wrote {a.output}: {len(langs)} languages, checkpoint sha256 {digest.hexdigest()}")
