"""Golden embedding fixture using the Cohere converter's shared GGUF writer."""

import argparse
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
            truncate=False, tokens=("3", "0", "3", "1", "2"), error=None):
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
        result = subprocess.run([probe, output, *tokens], capture_output=True, text=True, timeout=5)
        if error:
            assert result.returncode == 1 and error in result.stderr, result
        else:
            assert result.returncode == 0, result
            expected = [str(word << 16) for token in map(int, tokens)
                        for word in weights[token * 2:token * 2 + 2]]
            assert result.stdout.split() == ["2", "4", "64", "0.5", *expected], result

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
    run(tokens=("4",), error="invalid Cohere decoder token sequence")
    run(tokens=("-1",), error="invalid Cohere decoder token sequence")
    run()
    print("PASS: decoder embedding lookup, eight corrupt fixtures, invalid token IDs, and valid reload")


def check_checkpoint(probe, gguf, assets):
    # Use the publisher's captured model inputs for both transcript modes.
    samples = json.loads((assets / "tests/samples.json").read_bytes())["samples"]
    sample = next(row for row in samples if row["sample_id"] == "en_us-1671__row_000110")
    tokens = [token for mode in ("verbatim", "clean")
              for token in sample["outputs"][mode]["decoder_prompt_ids"]]
    with (assets / "model.safetensors").open("rb") as source:
        header_size, = struct.unpack("<Q", source.read(8))
        header = json.loads(source.read(header_size))
        spec = header["transf_decoder._decoder.embedding.token_embedding.weight"]
        assert spec["dtype"] == "BF16" and spec["shape"] == [16384, 1024]
        expected = []
        for token in tokens:
            source.seek(8 + header_size + spec["data_offsets"][0] + token * 2048)
            expected.extend(word << 16 for word in struct.unpack("<1024H", source.read(2048)))
    result = subprocess.run([probe, gguf, *map(str, tokens)], capture_output=True,
                            text=True, timeout=30, check=True)
    words = result.stdout.split()
    assert words[:4] == ["1024", "16384", "64", "0.5"]
    assert list(map(int, words[4:])) == expected
    print(f"PASS: {len(tokens)} decoder prompt embedding rows match publisher BF16 bytes")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("probe", type=Path)
    parser.add_argument("--gguf", type=Path)
    parser.add_argument("--assets", type=Path)
    args = parser.parse_args()
    if args.gguf and args.assets:
        check_checkpoint(args.probe.resolve(), args.gguf, args.assets)
    elif not args.gguf and not args.assets:
        with tempfile.TemporaryDirectory() as directory:
            check(args.probe.resolve(), Path(directory))
    else:
        parser.error("--gguf and --assets must be passed together")
