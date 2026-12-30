"""Reference audio for qwen3-tts-base-1.7b from the publisher's implementation (qwen-tts, PyTorch, CPU, float32).

  pip install torch qwen-tts==0.1.1 transformers==4.57.3
  python tests/golden/qwen3-tts-base-1.7b/generate.py CHECKPOINT_DIR OUT_DIR

Writes OUT_DIR/NN.wav and OUT_DIR/manifest.json; compare the manifest with the committed one.
"""
import hashlib
import importlib.metadata
import json
import sys
from pathlib import Path

import numpy as np
import soundfile
import torch
from qwen_tts import Qwen3TTSModel

HERE = Path(__file__).resolve().parent
checkpoint, out = Path(sys.argv[1]), Path(sys.argv[2])
out.mkdir(parents=True, exist_ok=True)
prompts = HERE.parents[1] / "fixtures" / "speech" / "quality-en-v1.jsonl"
rows = [json.loads(line) for line in prompts.read_text(encoding="utf-8").splitlines()[:4]]
ref_text = (HERE / "reference.txt").read_text(encoding="utf-8").strip()
torch.set_num_threads(8)
model = Qwen3TTSModel.from_pretrained(checkpoint, device_map="cpu", dtype=torch.float32)

manifest = {"model": "qwen3-tts-base-1.7b", "backend": "qwen-tts " + importlib.metadata.version("qwen-tts") + " PyTorch CPU float32",
            "revision": "fd4b254389122332181a7c3db7f27e918eec64e3", "format": "pcm s16le 24 kHz mono", "rows": []}
for i, row in enumerate(rows):
    torch.manual_seed(1000 + i)
    wavs, rate = model.generate_voice_clone(text=row["text"], language="English",
                                            ref_audio=str(HERE / "reference.wav"), ref_text=ref_text)
    assert rate == 24000
    pcm = (np.clip(wavs[0], -1, 1) * 32767).astype("<i2")
    soundfile.write(out / f"{i:02d}.wav", pcm, rate)
    manifest["rows"].append({"i": i, "id": row["id"], "seed": 1000 + i, "samples": len(pcm),
                             "pcm_sha256": hashlib.sha256(pcm.tobytes()).hexdigest()})
(out / "manifest.json").write_text(json.dumps(manifest, separators=(",", ":")) + "\n", encoding="utf-8")
