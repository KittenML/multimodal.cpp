#!/bin/bash
# Build the indic-conformer ort-cpu pack (vc_pack/) from the pinned vendor assets.
#
#   VENDOR_PY=envs/indic/bin/python TOOLS_PY=envs/pack/bin/python \
#     bash models/indic/cpu/tools/build_pack.sh <assets dir> <probe wav> [<probe wav> ...]
#
# VENDOR_PY: the vendor recipe environment (torch 2.5.1 CPU, onnxruntime 1.20.1) - reads the TorchScript
# preprocessor. TOOLS_PY: onnx 1.17 + onnxruntime 1.20.1 for graph surgery. Probe WAVs (mono 16 kHz PCM16, a few
# lengths) prove the padding-mask Where removal is a no-op on batch-1 inputs.
# Writes <assets>/vc_pack/: per language vocab_/mask_<lang>.txt and ctc_<lang>.onnx (all 22 languages), fbank.bin,
# encoder_ptable.onnx (exact linear_pos table), encoder_vc.onnx (+ exact Where removal), encoder_vc2.onnx (+ exact
# pointwise Conv -> MatMul) and pack.json naming the default encoder. Each rewrite must keep the encoder output bits
# identical (tools/check_exact.py rung E1) before pack.json may name it; this script records which graphs exist,
# the E1 proof is a separate step (see README).
set -euo pipefail
A=${1:?assets dir}; shift
T=$(cd "$(dirname "$0")" && pwd)
VP=${VENDOR_PY:-python3}
TP=${TOOLS_PY:-python3}
P=$A/vc_pack
mkdir -p "$P"
LANGS=$($TP -c "import json,sys; print(' '.join(sorted(json.load(open(sys.argv[1])))))" "$A/assets/vocab.json")
for L in $LANGS; do
  [ -f "$P/ctc_$L.onnx" ] && [ -f "$P/vocab_$L.txt" ] && continue
  $VP "$T/prepare_pack.py" --assets "$A" --lang "$L" > "$P/prepare-$L.log"
  $TP "$T/make_heads.py" --assets "$A" --lang "$L" >> "$P/prepare-$L.log"
done
[ -f "$P/encoder_ptable.onnx" ] || $TP "$T/make_ptable.py" --encoder "$A/assets/encoder.onnx" --out "$P/encoder_ptable.onnx"
if [ ! -f "$P/encoder_vc.onnx" ]; then
  FEATS=$(mktemp -d "$P/probe-XXXX")
  $VP "$T/dump_features.py" --assets "$A" --out "$FEATS" "$@"
  $TP "$T/make_nowhere.py" --encoder "$P/encoder_ptable.onnx" --features "$FEATS"/*.npz --out "$P/encoder_vc.onnx"
  rm -rf "$FEATS"
fi
[ -f "$P/encoder_vc2.onnx" ] || $TP "$T/make_pwmm.py" --encoder "$P/encoder_vc.onnx" --out "$P/encoder_vc2.onnx"
ENC=${PACK_ENCODER:-encoder_vc.onnx}
$TP - "$A" "$ENC" $LANGS <<'EOF'
import hashlib, json, sys
from pathlib import Path
a, enc, langs = Path(sys.argv[1]), sys.argv[2], sys.argv[3:]
def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        while b := f.read(1 << 20):
            h.update(b)
    return h.hexdigest()
p = a / "vc_pack"
files = sorted(x for x in p.iterdir() if x.suffix in (".onnx", ".txt", ".bin", ".data") and x.is_file())
manifest = {"schema": "multimodal.indic.pack.v1", "model": "ai4bharat/indic-conformer-600m-multilingual",
            "revision": "2a77d305038dfc502fd9464e7d028b90381976cb", "backend": "ort-cpu", "precision": "fp32",
            "encoder": enc, "languages": ["hi"], "all_languages": langs,
            "files": {x.name: sha(x) for x in files}}
(p / "pack.json").write_text(json.dumps(manifest, indent=1) + "\n")
print("pack.json", enc, len(langs), "languages", len(files), "files")
EOF
ls -la "$P" | sed -n '1,60p'
echo PACK_DONE
