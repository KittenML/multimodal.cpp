#!/bin/bash
# Assemble the Android pack from publisher assets and outputs of the decoder, weight and frontend exporters.
# ESPEAK_DATA points to the espeak-ng-data directory from espeakng-loader 0.2.4.
set -euo pipefail
A=${ASSETS:?ASSETS must point to the publisher assets}
PACK=${PACK:?PACK must point to the output directory}
O=${EXPORTS:?EXPORTS must contain native and e2e export directories}
F=${FRONTEND_DATA:?FRONTEND_DATA must point to the frontend exporter output}
S=${ESPEAK_DATA:?ESPEAK_DATA must point to compiled eSpeak dictionaries}
PY=${MITHI_PYTHON:-python3}
rm -rf -- "$PACK"
mkdir -p "$PACK/fe_assets/indic_encoder" "$PACK/mithi_fe_data"
cp "$O/native/mithi_decoder_fp32_arch.json" "$O/native/mithi_decoder_fp32.bin" "$PACK/"
cp "$O/e2e/mithi_small.msw" "$PACK/"
cp "$A/mithi_tts/vocab.json" "$A/kokoro_config.json" "$PACK/fe_assets/"
cp "$A/indic_encoder/spiece.model" "$A/indic_encoder/old2new.npy" "$PACK/fe_assets/indic_encoder/"
cp "$F/us_gold.json" "$F/us_silver.json" "$F/spacy_en.json" "$F/spacy_en.f32" "$F"/maya_tables_*.json "$PACK/mithi_fe_data/"
mkdir -p "$PACK/espeak-ng-data"
cp -r "$S/." "$PACK/espeak-ng-data/"
"$PY" - "$A" "$PACK" <<'PYEOF'
import json, sys, os
from safetensors import safe_open
A, P = sys.argv[1], sys.argv[2]
sys.path.insert(0, A)
cfg = json.load(open(os.path.join(A, "config.json")))
with safe_open(os.path.join(A, "writer.safetensors"), "pt") as f:
    voices = json.loads(f.metadata()["voices"])
import importlib.util
spec = importlib.util.spec_from_file_location("prosody_consts", os.path.join(A, "mithi_tts", "prosody.py"))
src = open(os.path.join(A, "mithi_tts", "prosody.py")).read()
wl = [l for l in src.splitlines() if l.startswith("WRITER_LANGS")][0]
WRITER_LANGS = eval(wl.split("=", 1)[1])
vocab = json.load(open(os.path.join(A, "mithi_tts", "vocab.json"), encoding="utf-8"))
pause = sorted({vocab[c] for c in " ,.!?;:—…" if c in vocab})
man = {"model": "Oomni/mithi-v1-flash", "revision": "01716823f690fe90d986d2deeb2d52e589fbf157", "voices": voices,
       "writer_langs": WRITER_LANGS, "pause_ids": pause, "breath_id": 7, "settings": cfg["inference"],
       "frontend": "native (mithi-phone): maya_norm + misaki-C++ + spaCy en_core_web_sm port + espeak-ng 1.52.0 helper"}
json.dump(man, open(os.path.join(P, "manifest.json"), "w"), indent=1)
print(json.dumps(man))
PYEOF
(cd "$PACK" && find . -type f ! -path './espeak-ng-data/*' ! -name SHA256SUMS -print0 | sort -z | xargs -0 sha256sum > SHA256SUMS && du -sh . && du -sh espeak-ng-data)
