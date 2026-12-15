"""Golden embedding fixture using the Cohere converter's shared GGUF writer."""

import json
import struct
import subprocess
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from safetensors_to_gguf import string, write_gguf


def check(probe, directory):
    weights = (0, 0x3F80, 0xBF80, 0x4000, 0x4040, 0, 0x4080, 0x4100)
    source = directory / "embedding.bin"
    source.write_bytes(struct.pack("<8H", *weights))
    config = {
        "encoder_config": {"feed_forward_residual_scale": 0.5},
        "decoder_config": {"hidden_size": 2, "vocab_size": 4},
        "pad_token_id": 0,
        "eos_token_id": 1,
        "bos_token_id": 2,
        "decoder_start_token_id": 3,
    }
    vocab = {"<pad>": 0, "<|endoftext|>": 1, "<|startoftranscript|>": 2, "\u2581": 3}
    tokenizer = {"model": {"type": "BPE", "vocab": vocab}}
    output = directory / "fixture.gguf"

    def run(*, architecture="cohere_asr_v2", shape=(4, 2), scale=64, wrong_dtype=False,
            truncate=False, error=None):
        metadata = [
            ("general.architecture", 8, string(architecture)),
            ("cohere_asr_v2.converter_version", 8, string("1")),
            ("cohere_asr_v2.config", 8, string(json.dumps(config))),
            ("tokenizer.huggingface.json", 8, string(json.dumps(tokenizer))),
            ("cohere_asr_v2.residual_stream_scale", 4, struct.pack("<I", scale)),
        ]
        spec = {"dtype": "BF16", "shape": shape, "data_offsets": (0, 16)}
        write_gguf(output, [("transf_decoder._decoder.embedding.token_embedding.weight", spec, source, 0)], metadata)
        if wrong_dtype:
            tensor_info = struct.pack("<I2QIQ", 2, 2, 4, 30, 0)
            data = output.read_bytes()
            assert data.count(tensor_info) == 1
            output.write_bytes(data.replace(tensor_info, struct.pack("<I2QIQ", 2, 2, 4, 1, 0)))
        if truncate:
            output.write_bytes(output.read_bytes()[:-17])
        result = subprocess.run([probe, output], capture_output=True, text=True, timeout=5)
        if error:
            assert result.returncode == 1 and error in result.stderr, result
        else:
            assert result.returncode == 0, result
            assert result.stdout.split() == ["2", "4", "64", "0.5", *map(str, weights)], result

    run()
    run(architecture="wrong", error="architecture")
    run(shape=(2, 4), error="embedding shape")
    run(wrong_dtype=True, error="BF16 decoder embedding")
    run(scale=32, error="residual scale")
    run(truncate=True, error="payload length")
    config["encoder_config"]["feed_forward_residual_scale"] = 1.0
    run(error="residual scale")
    config["encoder_config"]["feed_forward_residual_scale"] = 0.5
    config["bos_token_id"] = 1
    run(error="special token mismatch")
    config["bos_token_id"] = 2
    vocab["\u2581"] = 2
    run(error="tokenizer id")
    vocab["\u2581"] = 3
    run()
    print("PASS: decoder embedding, eight corrupt fixtures, and valid reload")


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as directory:
        check(Path(sys.argv[1]).resolve(), Path(directory))
