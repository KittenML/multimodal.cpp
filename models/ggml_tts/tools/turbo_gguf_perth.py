"""Add the publisher's Perth watermark encoder to the Chatterbox Turbo GGUF (asset preparation, not the serving path).

Copies every key and tensor of the source GGUF unchanged (the audio.cpp loader reads the same names as before) and
appends perth.c<i>_w [Co][K][Ci] F32, perth.c<i>_b [Co] F32, perth.c<i>_g int32 [K, Ci, Co, stride, pad, dil] and the
JSON string key voicecpp.perth, the layout models/ggml_tts/perth.cc reads. Weights: resemble-perth
PerthImplicitWatermarker (the watermarker ChatterboxTurboTTS.generate applies), same export as
models/turbo/cpu/tools/make_pack.py.

usage: python turbo_gguf_perth.py SOURCE.gguf OUT.gguf [--perth-gguf PERTH.gguf]
       python turbo_gguf_perth.py --perth-only PERTH.gguf
--perth-only writes just the Perth tensors and key (needs resemble-perth); --perth-gguf takes them from such a file
(or from any Perth-augmented GGUF) instead of importing resemble-perth, so hosts without torch can build the pack.
"""
import json
import sys

import gguf
import numpy as np


def perth_tensors():
    import perth
    wm = perth.PerthImplicitWatermarker()
    pn = wm.perth_net
    hp = pn.hp
    layers = list(pn.encoder.layers)
    tensors = {}
    for i, layer in enumerate(layers):
        conv = layer.conv
        w = conv.weight.detach().float().cpu().numpy()                       # [Co][Ci][K]
        tensors[f"perth.c{i}_w"] = np.ascontiguousarray(w.transpose(0, 2, 1))  # [Co][K][Ci]
        tensors[f"perth.c{i}_b"] = conv.bias.detach().float().cpu().numpy().copy()
        pad = conv.padding[0] if isinstance(conv.padding, tuple) else conv.padding
        tensors[f"perth.c{i}_g"] = np.array([conv.kernel_size[0], conv.in_channels, conv.out_channels,
                                             conv.stride[0], pad, conv.dilation[0]], np.int32)
    meta = {"sample_rate": hp.sample_rate, "n_fft": hp.n_fft, "hop": hp.hop_size, "win": hp.window_size,
            "window": hp.window_fn, "mag_min": hp.stft_magnitude_min, "subband": pn.subband, "headroom_db": 15,
            "acts": [bool(layer.act) for layer in layers], "mask_p": 0.05, "leaky_slope": 0.01,
            "source": "resemble-perth PerthImplicitWatermarker"}
    return tensors, meta


def perth_from_gguf(path):
    r = gguf.GGUFReader(path)
    meta = json.loads(r.fields["voicecpp.perth"].contents())
    tensors = {t.name: np.array(t.data).reshape([int(d) for d in reversed(t.shape)]) for t in r.tensors if t.name.startswith("perth.")}
    if not tensors:
        raise SystemExit(f"{path} has no Perth tensors")
    return tensors, meta


def perth_only(out):
    tensors, meta = perth_tensors()
    writer = gguf.GGUFWriter(out, arch="perth")
    writer.add_string("voicecpp.perth", json.dumps(meta))
    for name, array in tensors.items():
        writer.add_tensor(name, array)
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()


def main(source, out, perth_gguf=None):
    reader = gguf.GGUFReader(source)
    arch = reader.fields["general.architecture"].contents() if "general.architecture" in reader.fields else "chatterbox_turbo"
    names = {t.name for t in reader.tensors}
    if any(n.startswith("perth.") for n in names):
        raise SystemExit("source already has Perth tensors")
    extra, meta = perth_from_gguf(perth_gguf) if perth_gguf else perth_tensors()
    # audio.cpp keeps one logical name (and exact shape) per tensor index; the Perth tensors keep their own names.
    appended = {"audiocpp.tensor_names": list(extra),
                "audiocpp.tensor_ranks": [a.ndim for a in extra.values()],
                "audiocpp.tensor_shapes": [d for a in extra.values() for d in a.shape]}
    writer = gguf.GGUFWriter(out, arch=arch)
    for field in reader.fields.values():
        if field.name.startswith("GGUF.") or field.name == "general.architecture":
            continue
        kind = field.types[0]
        sub = field.types[-1] if kind == gguf.GGUFValueType.ARRAY else None
        value = field.contents()
        if field.name in appended:
            if field.name != "audiocpp.tensor_shapes" and len(value) != len(reader.tensors):
                raise SystemExit(f"{field.name} does not have one entry per tensor")
            value = list(value) + appended[field.name]
        writer.add_key_value(field.name, value, kind, sub_type=sub)
    writer.add_string("voicecpp.perth", json.dumps(meta))
    for t in reader.tensors:
        writer.add_tensor_info(t.name, t.data.shape, t.data.dtype, t.data.nbytes, t.tensor_type)
    for name, array in extra.items():
        writer.add_tensor_info(name, array.shape, array.dtype, array.nbytes)
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_ti_data_to_file()
    for t in reader.tensors:
        writer.write_tensor_data(t.data)
    for array in extra.values():
        writer.write_tensor_data(array)
    writer.close()
    print(json.dumps({"tensors": len(reader.tensors) + len(extra), "perth_layers": len(meta["acts"]), "out": out}))


if __name__ == "__main__":
    args = sys.argv[1:]
    if args[:1] == ["--perth-only"]:
        perth_only(args[1])
    else:
        main(args[0], args[1], args[3] if args[2:3] == ["--perth-gguf"] else None)
