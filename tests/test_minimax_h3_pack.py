#!/usr/bin/env python3
"""The MiniMax-H3-Image converter refuses an incomplete download before it writes a pack."""

import json
from pathlib import Path
import struct
import subprocess
import sys
from tempfile import TemporaryDirectory

CONVERTER = Path(__file__).resolve().parents[1] / "tools/minimax-h3-gguf.py"
CONFIGS = ("tokenizer/tokenizer.json", "vae_diffusers/config.json", "transformer_diffusers/config.json",
           "text_encoder/config.json", "model_index.json")
WEIGHTS = {"text_encoder": "model", "transformer_diffusers": "diffusion_pytorch_model",
           "vae_diffusers": "diffusion_pytorch_model"}

with TemporaryDirectory() as folder:
    source = Path(folder) / "source"
    header = json.dumps({"weight": {"dtype": "F32", "shape": [2], "data_offsets": [0, 8]}}).encode()
    for name in CONFIGS:
        (source / name).parent.mkdir(parents=True, exist_ok=True)
        (source / name).write_text('{"model": {"vocab": {"a": 0}}}')
    for component, stem in WEIGHTS.items():
        (source / component / f"{stem}.safetensors").write_bytes(struct.pack("<Q", len(header)) + header + bytes(range(8)))
        if component != "vae_diffusers":
            (source / component / f"{stem}.safetensors.index.json").write_text(
                json.dumps({"weight_map": {"weight": f"{stem}.safetensors"}}))

    def convert(pack):
        return subprocess.run([sys.executable, CONVERTER, source, pack], capture_output=True, text=True)

    for name, content in [(CONFIGS[0], text) for text in ('{"model": {"vocab": {"a"', "[]", "null", "{}", '{"model": {"vocab": {}}}')] + \
            [(name, text) for name in CONFIGS for text in (None, "")]:
        path, whole = source / name, (source / name).read_text()
        path.unlink() if content is None else path.write_text(content)
        result = convert(Path(folder) / "refused")
        assert result.returncode and str(path) in result.stderr and "Traceback" not in result.stderr, (name, content, result)
        assert not (Path(folder) / "refused").exists(), (name, content)
        path.write_text(whole)

    pack = Path(folder) / "pack"
    result = convert(pack)
    assert result.returncode == 0, result.stderr
    assert [row["tensors"] for row in json.loads(result.stdout)] == [1, 1, 1], result.stdout
    assert all((pack / name).read_bytes() == (source / name).read_bytes() for name in CONFIGS)

# A q8_0 pack for NVIDIA GPUs also has the text encoder's layers in Q8_0, and nothing else of that file.
sys.path.insert(0, str(CONVERTER.parent))
try:
    from gguf_retype import BF16, Q8_0, plan
except ImportError:  # no NumPy
    plan = None
if plan:
    types = {name: plan(BF16, name, (64, 64), Q8_0, False, only=r"^model\.language_model\.layers\.") for name in (
        "model.language_model.layers.7.mlp.up_proj.weight", "model.language_model.layers.7.input_layernorm.weight",
        "model.language_model.embed_tokens.weight", "model.visual.blocks.7.attn.qkv.weight")}
    assert list(types.values()) == [Q8_0, BF16, BF16, BF16], types
print("Incomplete MiniMax-H3-Image downloads are refused before conversion")
