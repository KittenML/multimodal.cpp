# chatterbox-turbo, HIP backend (`vck-hip`, RX 7900 XTX / gfx1100)

Chatterbox Turbo (Resemble AI) served natively through `multimodal.h` and `multimodal-server`; no Python in the serving
path. The CPU, CUDA and HIP backends share the plugin in `models/turbo/`.

| Stage | File | Notes |
|---|---|---|
| Text front end | `text.cc` | the reference's `punc_norm` + GPT-2 byte-level BPE (vocab, merges, added tags from the pack); ids identical to the reference tokenizer on 20,068 English fixtures |
| T3 (GPT-2 medium, 309 M) | `turbo_t3.cu`, `kernels/hip/turbo/t3_kernels.cuh`, `t3_pack.cc` | FP32 math; from the Q8_0 GGUF the matrices and embedding tables stay Q8_0 on the device and the GEMM and embedding kernels scale them on load (same values as dequantising on the host); continuous batching (up to `max_slots`), shared voice-prefix KV, paged KV with byte admission and preemption, one graph per row bucket, device sampler (Philox, fixed processor order); batch-invariant kernels |
| S3Gen render | `s3gen.cu`, `kernels/hip/turbo/render_kernels.cuh` | FP32 math: conformer encoder (rel-pos attention, one head at a time), 2-step meanflow estimator, HiFT (vck conv family); from the Q8_0 GGUF the linear layers stay Q8_0 on the device and are dequantised into one shared buffer before each GEMM; scratch grows with the longest request served (up to `max_new`); one request per render worker stream |
| Perth watermark | `perth.cc` | the reference's implicit watermark: libsoxr HQ resampling, STFT/iSTFT, 7-layer conv encoder on the GPU |
| Plugin | `turbo_hip.cc` | `vc::turbo::load_hip`: submit (tokenise + queue), one T3 thread, `render_workers` render threads, cancellation at every T3 step and before render |

## Build (ROCm 7.2.4; HIP builds need no GPU)

```sh
cmake --preset hip-gfx1100 -B build/hip -G Ninja -DMM_MODELS="stub;turbo" -DMM_BUILD_SERVER=ON [-DMM_TURBO_HIP_DEV=ON]
cmake --build build/hip --target multimodal-server multimodal-cli [turbo_hip_dev]
```
Needs `libsoxr-dev` (Perth's resampler, LGPL, linked dynamically).

## Weight pack (offline, once per asset set; Python allowed here)

```sh
python models/turbo/hip/tools/make_pack.py --assets assets/turbo --out assets/turbo/turbo.vcpack --device cuda
```
FP32 tensors of the pinned reference (chatterbox-tts 0.1.7, `ResembleAI/chatterbox-turbo` assets of the board),
plus values the reference computes identically for every request (bundled-voice T3 prefix, speaker projection,
the two meanflow time embeddings, the rel-pos table), the tokenizer tables and the Perth weights.

## Serve

`tools/models-xtx.json` (engine lane `amd-rx7900xtx`, `lanes_json` = `config/lanes.json`), then
`multimodal-server --config models-xtx.json --host 127.0.0.1 --port 8000`. Options: `pack`, `max_slots` (64),
`render_workers` (3), `kv_mb` (6144), `max_new` (1001), `graphs` (true), `watermark` (`perth` | `none`).
Requests: OpenAI `/v1/audio/speech` with `seed`, `temperature` (0.8), `top_p` (0.95), `top_k` (1000),
`repetition_penalty` (1.2); `min_p` and `cfg_scale` fail closed (Turbo ignores them upstream).

## Tests

- `tools/parity.py text|render|t3` (reference environment on the host): tokenizer/punc_norm identity; render
  parity with the reference's own random draws injected (mu, f0, PCM, source-injected HiFT, Perth); T3 batch
  invariance (alone vs batches of 16 and 64) and identity with the earlier implementation engine.
- `tools/plugin_check.py` (production path): PCM bytes identical at c1 / c16 / c64 and across two fresh server
  processes; optional golden hashes.
