#!/usr/bin/env python3
"""Convert the pinned NVIDIA Nemotron 3 Diarization checkpoint to F32 GGUF, bit for bit (no dependencies).

  convert_nemotron_diar_gguf.py ASSETS OUT.gguf
ASSETS holds config.json, processor_config.json and model.safetensors. For the other weight precisions, rewrite OUT
with gguf_retype.py.
"""
import argparse
import hashlib
import json
import math
import struct
from pathlib import Path

from safetensors_to_gguf import ALIGN, string, tensors, write_gguf

CONVERTER_VERSION = "1"
PUBLISHER = "nvidia/Nemotron-3-Diarization"
REVISION = "52a432672732425e4c19765b9fec9b5810e6f4ba"
CHECKPOINT_SHA256 = "c074d86335b3b794f8fa5edc25594558f128bdb3914d27806a3a5a2e44963cb6"
TENSORS = 417
# The runner's sizes and speaker-cache constants are compiled in, so any other value is a different model.
MODEL = dict(chunk_length=340, chunk_right_context=40, fifo_length=40, speaker_cache_update_period=300)
ENCODER = dict(hidden_size=512, num_hidden_layers=31, num_attention_heads=8, num_key_value_heads=8,
               intermediate_size=2048, num_mel_bins=128, subsampling_factor=8, partial_rotary_factor=1.0,
               hidden_act="gelu",
               rope_parameters=dict(partial_rotary_factor=1.0, rope_theta=10000.0, rope_type="default"))
HEAD = dict(audio_hidden_size=512, hidden_size=192, num_speakers=8, subsampling_factor=8)
CACHE = dict(speaker_cache_length=264, fifo_length=264, speaker_cache_update_period=222,
             speaker_cache_silence_frames_per_speaker=1, prediction_score_threshold=0.25,
             latest_frames_score_boost=0.05, strong_boost_rate=0.75, weak_boost_rate=1.5, min_positive_scores_rate=0.5)
FRONTEND = dict(feature_size=128, sampling_rate=16000, hop_length=160, n_fft=512, win_length=400, preemphasis=0.97)
LATENCY = dict(low_latency=[9, 4], very_low_latency=[6, 2], ultra_low_latency=[3, 1])

LAYER = {"layer_norm1": "attn_norm", "self_attn.q_proj": "attn_q", "self_attn.k_proj": "attn_k",
         "self_attn.v_proj": "attn_v", "self_attn.o_proj": "attn_o", "layer_norm2": "ffn_norm", "mlp.fc1": "ffn_up",
         "mlp.fc2": "ffn_down"}
OTHER = {"model.audio_tower.embedder.projection": "proj_in", "model.audio_tower.input_layer_norm": "input_norm",
         "model.audio_tower.layer_norm": "norm", "model.proj": "head_proj", "model.upsampler.conv": "upsample",
         "classifier.dense": "classifier.dense", "classifier.out_proj": "classifier.out"}


def rename(name):
    """Publisher tensor name -> pack name (ggml limits names to 63 bytes)."""
    if name == "silence_embeds":
        return name
    base, _, leaf = name.rpartition(".")
    if base in OTHER:
        return f"{OTHER[base]}.{leaf}"
    prefix = "model.audio_tower.layers."
    if base.startswith(prefix):
        index, _, part = base[len(prefix):].partition(".")
        if part in LAYER:
            return f"blk.{index}.{LAYER[part]}.{leaf}"
    raise ValueError(f"{name}: unknown tensor")


def expect(source, values, wanted):
    for key, value in wanted.items():
        if values.get(key) != value:
            raise ValueError(f"{source}: {key} is {values.get(key)!r}, this runner supports {value!r}")


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def convert(assets, output):
    config = json.loads((assets / "config.json").read_text())
    processor = json.loads((assets / "processor_config.json").read_text())
    expect("config.json", config, MODEL)
    expect("config.json audio_config", config["audio_config"], ENCODER)
    expect("config.json head_config", config["head_config"], HEAD)
    expect("config.json streaming_config", config["streaming_config"], CACHE)
    expect("processor_config.json feature_extractor", processor["feature_extractor"], FRONTEND)
    expect("processor_config.json streaming_modes", processor["streaming_modes"], LATENCY)

    source = assets / "model.safetensors"
    checkpoint = sha256(source)
    if checkpoint != CHECKPOINT_SHA256:
        raise ValueError(f"model.safetensors: SHA-256 mismatch for {REVISION}")
    chosen = []
    for name, spec, shard, base in tensors(source):
        begin, end = spec["data_offsets"]
        if spec["dtype"] != "F32" or end - begin != 4 * math.prod(spec["shape"]):
            raise ValueError(f"{name}: expected a dense F32 tensor")
        chosen.append((rename(name), spec, shard, base))
    if len(chosen) != TENSORS:
        raise ValueError(f"{len(chosen)} tensors, expected {TENSORS}")

    def text(key, value):
        return (key, 8, string(value))

    metadata = [
        ("general.alignment", 4, struct.pack("<I", ALIGN)),
        text("general.architecture", "nemotron_diar"),
        text("general.name", "Nemotron 3 Diarization"),
        text("general.license", "openmdw-1.1"),
        text("general.source.url", f"https://huggingface.co/{PUBLISHER}/tree/{REVISION}"),
        text("nemotron_diar.converter_version", CONVERTER_VERSION),
        text("nemotron_diar.source_sha256", checkpoint),
    ]
    write_gguf(output, chosen, metadata)
    print(f"SHA-256 {sha256(output)}  {output}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("assets", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    try:
        convert(args.assets, args.output)
    except (OSError, ValueError, KeyError) as error:
        parser.exit(1, f"{error}\n")


if __name__ == "__main__":
    main()
