# IndicConformer 600M on NVIDIA GPUs (`vck-cuda`)

The CUDA backend of the `indic-conformer` plugin. It serves ai4bharat IndicConformer 600M
multilingual (22 languages; CTC and RNNT heads) through the Multimodal.cpp C ABI (`core/include/multimodal.h`) and
`multimodal-server` (`POST /v1/audio/transcriptions`). No Python and no TorchScript on the request path.

| File | What it is |
|---|---|
| `mm_indic.cu` | the engine: CUDA log-mel front end (cuFFT), dw-striding subsampling, 24 FastConformer layers on varlen-packed rows (no padding), cuBLASLt GEMMs with pinned autotuned algorithms, per-language CTC heads, exact g-cached greedy RNNT; C API `indic_cuda.h` |
| `cuda_backend.cc` | `vc::indic::load_cuda`: the `ModelInstance` (validation, WAV/PCM input, queue, one device thread with continuous cross-request batching, detokenisation, events) |
| `backend.cmake` | adds the sources to `mm_model_indic` in CUDA builds |
| `tools/export_pack.py` | vendor assets -> one safetensors pack (weights, front-end constants, vocabularies) |
| `tools/fleurs_fixtures.py`, `tools/vendor_reference.py` | FLEURS fixtures; vendor reference transcripts (model_onnx.py, unchanged) |
| `tests/golden_server.py`, `tests/golden.json` | the golden test (24 FLEURS clips x 6 languages x both heads == vendor CPU FP32 reference) |
| `python/` | ctypes parity and benchmark tools (`parity_native.py`, `bench_native.py`, `batch_invariance.py`) |

## Build (Ubuntu 24.04, CUDA >= 12.8, RTX 30xx or newer)

```sh
sudo apt-get install -y build-essential cmake ninja-build libboost-dev nlohmann-json3-dev
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DMM_GPU=CUDA -DCMAKE_CUDA_ARCHITECTURES=86 \
  -DMM_MODELS=indic -DMM_BUILD_SERVER=ON -DMM_BUILD_TESTS=OFF -DMM_BUILD_CLI=OFF
cmake --build build --target multimodal-server -j
```
(`CMAKE_CUDA_ARCHITECTURES=86` builds only sm_86; drop it to build every arch of the preset.)

## Pack

```sh
# vendor assets (HF token with access to the gated repo), pinned revision
python3 -m pip install huggingface-hub==0.36.0 onnx==1.17.0 numpy==1.26.4 torch==2.5.1
huggingface-cli download ai4bharat/indic-conformer-600m-multilingual --revision 2a77d305038dfc502fd9464e7d028b90381976cb --local-dir assets
python3 models/indic/cuda/tools/export_pack.py assets/assets indic.safetensors   # 2.55 GB, sha256 ed8c3212...
```

## Run

```sh
cat > indic.json <<'EOF'
{"engines": {"gpu0": {"device_kind": "cuda", "device": 0, "lanes_json": "config/lanes.json"}},
 "models": [{"name": "indic-conformer", "backend": "multimodal", "engine": "gpu0", "plugin": "indic-conformer",
             "pack": "indic.safetensors", "options": {"math": "f32", "algo_cache": "algo"},
             "max_inflight": 1024, "max_queue": 8192, "queue_timeout_ms": 600000}]}
EOF
build/bin/multimodal-server --config indic.json --host 127.0.0.1 --port 8000
curl -s -F model=indic-conformer -F language=hi -F file=@clip.wav http://127.0.0.1:8000/v1/audio/transcriptions
curl -s -F model=indic-conformer -F language=ta -F 'control={"decoder":"rnnt"}' -F file=@clip.wav http://127.0.0.1:8000/v1/audio/transcriptions
```
`language` is required (hi, bn, ta, te, mr, ur, as, brx, doi, gu, kn, kok, ks, mai, ml, mni, ne, or, pa, sa, sat, sd);
an unknown language is a 400 `invalid_language`. Audio up to 163 s (2,048 encoder frames); 16 kHz WAV is used as is,
other rates are resampled (a labelled input transform).

Options (`options` in the server config, all optional): `math` f32 (default, the reference precision) | tf32 (T32
class, labelled P), `decoder` ctc | rnnt (default head), `default_language`, `max_batch` (32), `max_rows` (8192),
`chunk_rows` (0), `max_audio_s` (163), `max_queue` (4096), `coalesce_us` (0), `algo_cache`, `fixed_rows` (0;
batch-invariant GEMMs), `pretune_rows` (4096), `rnnt_frame_scan` (16), `gemm_search` heuristic | exhaustive, `warmup`.

## Test

```sh
python3 models/indic/cuda/tools/fleurs_fixtures.py --root fleurs6 --splits test   # google/fleurs @ 70bb2e84
python3 models/indic/cuda/tests/golden_server.py --server build/bin/multimodal-server --pack indic.safetensors \
  --fleurs fleurs6 --lanes-json config/lanes.json          # PASS, 73 checks
```
