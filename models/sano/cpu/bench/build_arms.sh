#!/usr/bin/env bash
# Build the Sano CPU competitor-arm servers (bench tooling; never in the serving path). Same HTTP surface, same
# audio.cpp-port text front end and int16 conversion as the Multimodal.cpp plugin (except sherpa: its own front end).
#   sano-arm-vendor : Ampixa sanoTTS MIT C runtime at the board pin c1fc3589 (mcu/src, -O3 -march=native, SANO-22),
#                     composed exactly as the vendor's own runtime (mcu/ports/wasm/snt_voice_wasm.c)
#   sano-arm-ort    : ONNX Runtime CPU EP (prebuilt, MLAS) on the KittenML Piper-signature export (SANO-23)
#   sano-arm-sherpa : sherpa-onnx C API (pip wheel's libsherpa-onnx-c-api.so) on the same ONNX graph
# Env: ARMS=work/arms (vendor-sanotts/, ort/, exportenv/), SRC=<models/sano/src>, OUT=$ARMS/build
set -euo pipefail
ARMS=${ARMS:-work/arms}
HERE=$(cd "$(dirname "$0")" && pwd)
SRC=${SRC:-$HERE/../../src}
B=${OUT:-$ARMS/build}
V=$ARMS/vendor-sanotts/mcu
mkdir -p $B
: > $B/versions.txt
git -C $ARMS/vendor-sanotts log -1 --format='vendor %H %cI' >> $B/versions.txt
for f in src/snt_front_f32.c src/snt_piperlite.c ports/wasm/snt_voice_wasm.c; do
  gcc -O3 -march=native -std=c99 -I$V/include -I$V/src -c $V/$f -o $B/$(basename $f .c).o
done
g++ -O3 -march=native -std=c++17 -DARM_WITH_VENDOR -iquote $SRC $HERE/arm_server.cpp $SRC/frontend.cpp \
  $B/snt_front_f32.o $B/snt_piperlite.o $B/snt_voice_wasm.o -o $B/sano-arm-vendor -ldl -lpthread
echo built $B/sano-arm-vendor
if [ -d $ARMS/ort ]; then
  g++ -O3 -march=native -std=c++17 -DARM_WITH_ORT -iquote $SRC -I$ARMS/ort/include $HERE/arm_server.cpp $SRC/frontend.cpp \
    -o $B/sano-arm-ort -L$ARMS/ort/lib -lonnxruntime -Wl,-rpath,$ARMS/ort/lib -ldl -lpthread
  echo "ort $(cat $ARMS/ort/VERSION 2>/dev/null)" >> $B/versions.txt
  echo built $B/sano-arm-ort
fi
SH=$(ls -d $ARMS/sherpaenv/lib/python3*/site-packages/sherpa_onnx 2>/dev/null | head -1)  # sherpa-onnx 1.13.8 (2.x dropped the built-in espeak-ng front end)
[ -n "$SH" ] || SH=$(ls -d $ARMS/exportenv/lib/python3*/site-packages/sherpa_onnx 2>/dev/null | head -1)
if [ -n "$SH" ] && [ -f $SH/lib/libsherpa-onnx-c-api.so ]; then
  g++ -O3 -march=native -std=c++17 -DARM_WITH_SHERPA -iquote $SRC -I$SH/include $HERE/arm_server.cpp $SRC/frontend.cpp \
    -o $B/sano-arm-sherpa -L$SH/lib -lsherpa-onnx-c-api -Wl,-rpath,$SH/lib -ldl -lpthread
  echo "sherpa-onnx $($(dirname $(dirname $(dirname $(dirname $SH))))/bin/python -c 'import sherpa_onnx;print(sherpa_onnx.__version__)' 2>/dev/null)" >> $B/versions.txt
  echo built $B/sano-arm-sherpa
fi
cat $B/versions.txt
