# Sano (SanoTTS piper-lite "amy") on AMD GPUs: backend `hip-sano` of the `sano` plugin

GPL distribution only (`-DMM_GPL=ON`; the eSpeak-ng front end is dlopen'ed at run time). FP32 FFMA
everywhere (X tier, the reference's precision). Output bytes do not depend on batch composition, launch plan, halo
tiling or run-ahead depth, and are byte-identical to the earlier standalone HIP implementation.

| piece | file |
|---|---|
| shared plugin entry (picks the backend from lanes.json) | `../{CMakeLists.txt,backend.h,plugin.cc}` |
| ModelInstance + `vc::sano::load_hip` (options, events, cancel, deadlines) | `instance.cc` |
| front-end driver, host duration/token stages, batcher, run-ahead, halo tiling | `src/engine.{h,cpp}`, `src/sano_model.{h,cpp}` |
| GPU frame stage + decoder (direct-conv kernels, ragged batches, 2 staging slots) | `../../../kernels/hip/sano/sano_gpu.{h,hip}` |
| vendored audio.cpp 44ec8089 front end (byte-identical, Apache-2.0) | `third_party/audiocpp/` |
| tools: kernel check + GPU-only bench, in-process CLI, C-ABI HTTP front | `tools/sano_bench.cpp`, `tools/sano_cli.cpp`, `tools/sano_abi_server.cc` |
| golden test, pack fetch | `tools/golden_check.sh`, `tools/fetch_pack.sh`, `golden/load-en-16.sha256` |
| Comparison runtime (MIGraphX; bench builds only, `-DMM_SANO_HIP_MIGRAPHX=ON`) | `bench/migx_backend.cpp` |

## Build, test, serve (ROCm 7.2 Linux host)

Configure with the nlohmann_json 3.11.3 CMake package available.

```bash
cmake --preset hip-gfx1100 -B build -G Ninja -DMM_MODELS="stub;sano" -DMM_GPL=ON -DMM_BUILD_SERVER=ON
cmake --build build --target multimodal_core multimodal-server multimodal-cli sano_bench sano_cli
models/sano/hip/tools/fetch_pack.sh path/to/sano-pack            # amy-f32.gguf, config.json, eSpeak-ng 0.2.4
models/sano/hip/tools/golden_check.sh build path/to/sano-pack .   # 16 PCM hashes (engine c16) + 2 via multimodal.h
cat > models.json <<'EOF'
{"engines": {"gpu0": {"device_kind": "hip", "device": 0, "lanes_json": "config/lanes.json"}},
 "models": [{"name": "sano", "backend": "multimodal", "engine": "gpu0", "plugin": "sano", "pack": "path/to/sano-pack",
             "options": {}, "max_inflight": 256, "max_queue": 1024, "queue_timeout_ms": 60000}]}
EOF
build/bin/multimodal-server --config models.json --host 127.0.0.1 --port 8000 --threads 8
```
`lanes_json` is required: the built-in lanes table carries no GPL rows, `config/lanes.json` maps (`sano`, `amd`) to
`hip-sano`.

## Options (`models[].options`)

| key | default | meaning |
|---|---|---|
| `max_batch_frames` | 8192 | device arena = frames per GPU batch (~75 KiB/frame; 8192 -> ~630 MB) |
| `tile_frames`, `halo_frames` | 4096, 40 | longer segments run as exact halo tiles (halo >= receptive field) |
| `run_ahead`, `run_ahead_frames` | 2, max/2 | GPU batches in flight; queue a second only with >= this many frames waiting |
| `host_threads` | allowed CPUs - 1 | front end + host stages + joins (sized from the process affinity mask) |
| `text_chunk_size` | 280 | audio.cpp sentence chunking (codepoints); also per request via `control_json` |
| `warmup` | true | one short synthesis at load |
| `gguf`, `config`, `espeak_library`, `espeak_data` | in the pack | explicit paths |
