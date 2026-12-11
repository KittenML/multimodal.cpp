#!/usr/bin/env bash
# SANO-23 HIP arm probe: KittenML ONNX export (sano-cuda's export_onnx.py/convert_pack.py, copied read-only from
# wt/sano-cuda @ 4205693, models/sano/cuda/{tools,bench/onnx}) + MIGraphX (ROCm 7.2.4 apt) on the XTX.
#   setup_migx.sh install | export | perf B F N
set -euo pipefail
export PATH=/opt/rocm/bin:$PATH HSA_ENABLE_DXG_DETECTION=1 DEBIAN_FRONTEND=noninteractive
L=work/sano-lane; M=$L/migx; H=work/sano-lane-host/migx
mkdir -p $M
case "$1" in
install)
  apt-get install -y -qq migraphx migraphx-dev half >/dev/null 2>&1 || apt-get install -y -qq migraphx
  dpkg -l | grep -i migraphx | awk '{print $2, $3}'
  [ -x $M/venv/bin/python ] || python3 -m venv $M/venv
  $M/venv/bin/pip install -q --index-url https://download.pytorch.org/whl/cpu torch==2.7.1
  $M/venv/bin/pip install -q numpy==1.26.4 onnx==1.18.0
  $M/venv/bin/python -c "import torch, onnx; print('torch', torch.__version__, 'onnx', onnx.__version__)"
  echo MIGX_INSTALL_OK;;
export)
  $M/venv/bin/python $H/convert_pack.py --package $L/ref/amy-en-1p46m --output $M/pack
  OMP_NUM_THREADS=8 $M/venv/bin/python $H/export_onnx.py --pack $M/pack --out $M/onnx
  ls -la $M/onnx
  echo MIGX_EXPORT_OK;;
exportframe)
  $M/venv/bin/python $H/export_frame.py --pack $M/pack --out $M/onnx
  $M/venv/bin/python $H/export_frame.py --pack $M/pack --out $M/onnx --int16
  ls -la $M/onnx; echo MIGX_EXPORTFRAME_OK;;
perf)
  B=${2:-16}; F=${3:-640}; N=${4:-200}
  /opt/rocm/bin/migraphx-driver perf --onnx $M/onnx/sano_acoustic.onnx \
    --input-dim @ids $B $N @tok_feats $B 2 $N @tok_mask $B 1 $N @frame_tok $B $F @frame_feats $B 3 $F @frame_mask $B 1 $F \
    --iterations 20 2>&1 | tail -40;;
esac
