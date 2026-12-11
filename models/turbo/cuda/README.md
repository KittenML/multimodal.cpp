# chatterbox-turbo, vck-cuda backend (models/turbo/cuda)

Chatterbox Turbo (Resemble AI) on NVIDIA GPUs as a Multimodal.cpp plugin: the pinned reference's
`ChatterboxTurboTTS.generate()` semantics in C++/CUDA, no Python in the serving path.

| Stage | Code | Precision |
|---|---|---|
| Front end: `punc_norm` + GPT-2 byte-level BPE (HF tokenizer.json, added tags such as `[laugh]`) | `tokenizer.cc` | exact (ids identical to HF on 1,051 texts) |
| T3: GPT-2 medium speech-token LM, continuous batching, paged KV, shared voice prefix, CUDA graph per row bucket, device sampler (temperature, top-k, top-p, repetition penalty: HF order) | `turbo_t3.cu`, `t3_kernels.cuh` (shared with the HIP backend, in CUDA syntax) | fp32 FFMA |
| S3Gen flow: UpsampleConformerEncoder (rel-pos attention) + 2-step meanflow ConditionalDecoder, batched across requests, R-exact (prompt + generated tokens) | `s3gen.cu`, `ops.cu` | fp32 (cuBLAS pedantic, cuDNN FMA math, SIMT flash attention) |
| HiFT vocoder: F0 predictor, SineGen (9 harmonics), Snake resblocks, iSTFT, trim fade | `s3gen.cu` (convs on the shared `vck` kernels) | fp32 |
| Perth implicit watermark (resemble-perth) | `perth.cu` (cuFFT + cuDNN, libsoxr HQ resampling) | fp32 |
| Plugin glue (multimodal.h) | `plugin_cuda.cc` -> `vc::turbo::load_cuda` | |

Threads: decode (T3 steps), flow (encoder + estimator), vocoder (HiFT), post (Perth, PCM, completion). Each owns its
CUDA stream and library handles. Output: one AUDIO event with the whole utterance (pcm s16le / wav / f32), then DONE.

## Build (Ubuntu 24.04, CUDA 12.8 toolkit, sm_86)

```sh
sudo apt-get install -y cmake ninja-build g++ libcudnn9-dev-cuda-12 libsoxr-dev nlohmann-json3-dev libboost-dev
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DMM_GPU=CUDA -DCMAKE_CUDA_ARCHITECTURES=86 \
  -DMM_MODELS="stub;turbo" -DMM_BUILD_SERVER=ON -DMM_BUILD_TESTS=OFF
cmake --build build -j 16          # build/bin/multimodal-server, build/bin/turbo-cli, build/lib/libmultimodal.so
```

Runtime host needs: NVIDIA driver >= 570, `libcudnn9-cuda-12`, `libsoxr0` (the build links cuBLAS/cuFFT from the
CUDA runtime).

## Model pack (asset preparation, offline; Python allowed here)

The pack is one safetensors file (T3 weights + the built-in voice's 376-row conditioning prefix, S3Gen weights with
HiFT weight norm folded, the built-in voice's prompt tokens/mel/speaker vector, Perth encoder) plus `tokenizer/`.
It is exported from the pinned reference (chatterbox-tts 0.1.7, `adapters/requirements-turbo.lock.txt` of the
benchmark tooling) and is byte-reproducible across hosts (sha256 `5605637a...`, 2,055,837,336 bytes):

```sh
python models/turbo/tools/export_pack.py --assets assets/turbo --out path/to/turbo
```

## Run

```sh
cat > server-turbo.json <<'EOF'
{"engines": {"gpu0": {"device_kind": "cuda", "device": 0, "lane": "nvidia-rtx3060", "lanes_json": "config/lanes.json"}},
 "models": [{"name": "chatterbox-turbo", "backend": "multimodal", "engine": "gpu0", "plugin": "chatterbox-turbo",
             "pack": "path/to/turbo", "options": {"max_slots": 64, "render_batch": 8, "kv_gib": 3.5, "t3_cublas": 1},
             "max_inflight": 96, "max_queue": 256, "queue_timeout_ms": 600000}]}
EOF
build/bin/multimodal-server --config server-turbo.json --host 127.0.0.1 --port 8300 --allow-no-auth
curl -s -o out.pcm -H 'Content-Type: application/json' -d '{"model":"chatterbox-turbo","input":"Hello there.",
  "voice":"default","response_format":"pcm","stream":true,"seed":7}' http://127.0.0.1:8300/v1/audio/speech
```

Request fields: `input`, `voice` (`default` only), `seed`, `temperature` (0.8), `top_k` (1000), `top_p` (0.95),
`repetition_penalty` (1.2); `min_p` must be 0 and `max_tokens` 1001 (the upstream fixed cap); `speed`, presets and
cfg are refused (fails closed). Plugin options: `max_slots`, `max_rows`, `kv_gib`, `render_batch`, `render_min`,
`render_wait_ms`, `max_queue`, `watermark` (off only with the lab flag), `graphs`, `t3_cublas`.

Profiles:
- **Throughput (default):** `{"max_slots": 64, "kv_gib": 3.5, "render_batch": 8, "t3_cublas": 1}`: T3 GEMMs run on cuBLAS
  fp32 above per-shape row thresholds and the flow batches requests; same seed + same text gives the same bytes at the
  same concurrency, but not across batch compositions.
- **Deterministic:** `{"render_batch": 1, "t3_cublas": 0}`: every request's bytes are independent of what else runs
  (T3 rows use the fixed-split kernels, each request renders alone); the model then reports MM_CAP_BATCH_INVARIANT and
  MM_CAP_SEEDED_DETERMINISM. Costs 3-14% throughput (dev screens).
- **Memory:** device memory = 2.7 GB + `kv_gib`; one KV page holds 64 positions (12.6 MB fp32 for 24 layers); a request
  needs about (text tokens + 1 + generated tokens) / 64 pages. RSS after load is about 0.5 GB (pack pages released).

## Parity and lab tools

```sh
python models/turbo/tools/tok_ref.py --assets A --in texts.jsonl --out ref.jsonl      # reference ids
build/bin/turbo-cli tokenize --pack P --in texts.jsonl --out ours.jsonl                 # ours (compare)
python models/turbo/tools/golden_s3gen.py --assets A --out G                            # reference render dumps
build/bin/turbo-cli render-parity --pack P --golden G --batch                           # mel/wav SNR vs reference
build/bin/turbo-cli synth --pack P --text "..." --seed 7 --out out.wav
build/bin/turbo-cli bench --pack P --in texts.jsonl --conc 16 --n 96                    # in-process closed loop
```

Environment switches (A/B only): `TURBO_VCK=0` (HiFT on cuDNN), `TURBO_T3_PRIO`, `TURBO_FLOW_PRIO`, `TURBO_VOC_PRIO`.
