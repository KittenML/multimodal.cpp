# indic-conformer, phone backend `vcn-arm64`

IndicConformer 600M multilingual (ai4bharat/indic-conformer-600m-multilingual @ 2a77d305, CTC and RNNT heads,
22 languages) as the `vcn-arm64` backend of the shared `indic-conformer` plugin (`models/indic/`). It uses a native FastConformer encoder with the core CPU kernels (`kernels/cpu`, `mm_cpu`) and
an 8x12 NEON GEMM (`kernels/cpu/indic/gemm12.*`), greedy CTC and RNNT decoders, the NeMo filterbank. No ONNX
Runtime, no Python. FP32 (X tier). Served through `multimodal.h` like every plugin; on Android, through the AAR
(`packaging/android`).

Numerics: every GEMM/GEMV output is one fp32 FMA chain in a fixed k order, elementwise math is the portable
exp/sigmoid/tanh (`vc::numerics`, NEON versions bit-identical), reductions have a fixed order. So the arm64 build and
the x86-64 build give the same bits for the same input, for any thread count and either GEMM path (8x12 or the core
6x16): the quality gate runs off-device on x86 (`tests/` checks the encoder-output hash per clip).

## Build

| Target | Command (from the repo root) |
|---|---|
| Android arm64 (`libmultimodal.so` with the backend) | `ANDROID_NDK=<ndk r27d> cmake --preset android-arm64 -B build/a64 -DMM_MODELS="stub;indic"` then `cmake --build build/a64` |
| x86-64 (same bits; gate + CI) | `cmake --preset cpu-avx2 -B build/x86 -DMM_MODELS="stub;indic" -DMM_INDIC_PHONE=ON` then `cmake --build build/x86` |
| Developer tools | add `-DMM_INDIC_PHONE_TOOLS=ON` (`indic_vc_cli`, `gemm12_tool`, `vmath_test`); `-DMM_INDIC_PHONE_ORT_ROOT=<onnxruntime-android AAR dir or Linux release>` adds the bar arm `indic_phone_cli` |
| AAR | `BUILD=build/a64 OUT=dist bash packaging/android/build_aar.sh` |

Tests (x86): `ctest -L indic_phone` (also in `-L cpu`): `indic_phone_gemm12_check` (8x12 GEMM == `vc::cpu::gemm_ref`
bit for bit, 240 cases), `indic_phone_vmath_test` (NEON exp/swish == scalar), `indic_phone_abi_test` (ABI contract;
`INDIC_PHONE_PACK=<pack>` adds the request-level checks: language required, unknown control keys refused, s16 == f32,
cancel).

## Pack

A directory with `assets/` (the vendor files, unmodified) and `vc_pack/`:
1. Download the publisher assets from Hugging Face using a token with access.
2. Use `models/indic/cpu/tools/prepare_pack.py` for `vc_pack/fbank.bin`. The 24 `linear_pos` tables are prepared with
   `make_ptable.py`, `make_nowhere.py` and `tools/relink_external.py`.
3. `python models/indic/phone/tools/make_native_index.py --assets <pack> --lang all` -> `vc_pack/vcn_index.txt`,
   `vcn_small.bin` (CTC heads for all 22 languages, RNNT prediction net + joints), `vocab_<lang>.txt`, and
   `manifest.json` (size + SHA-256 of every file the backend reads). Pin it with `mm_model_desc.sha256` = SHA-256 of
   `manifest.json` and `mm_model_desc.revision` = `2a77d305038dfc502fd9464e7d028b90381976cb`.

## Request contract (shared by the Indic backends)

- `language` required (`hi`, `bn`, `ta`, `te`, `mr`, `ur`, ... any language of the pack; `hi-IN` style region ignored);
  missing or unknown -> 400 `invalid_language`.
- `control_json` `{"decoder": "ctc" | "rnnt"}`; unknown keys or values -> 400 `invalid_request`.
- Input: PCM s16 / f32 mono 16 kHz, or a WAV container (PCM16 / float32, mono, 16 kHz). Other rates: 400
  `invalid_audio` (resample before submitting). A recording over 25 s is cut at quiet moments and decoded in parts.
  A live stream is limited to 81.9 s (163.8 s with the GGML engine): 413 `audio_too_long`.
- Events: one final TRANSCRIPT (segment [0, duration], `fields_json` = language, decoder, encoder_frames,
  effective_batch_requests, plus `words` [{word, start, end}] with `timestamps = WORD`), optional METRICS (stage times,
  encoder hash) with `MM_REQ_METRICS`, then DONE.
- One worker thread per model (constructs the engine, so only the worker is pinned), FIFO; cancel: queued requests end
  at dequeue, the running one at the next encoder layer / decoder frame; deadlines checked at dequeue.

options_json: `threads` (default: cores with cpu_capacity >= 40% of the fastest), `cores` (cpu list, fastest first;
default by cpu_capacity), `spin_us` (300), `gemm` (0 = 8x12 on arm64; 16 = core path), `language` (head loaded at
load time), `profile` (stage timers in METRICS).

On Android, `position_cache_frames` (0–1024) can reduce the 8x12 path’s host RAM. The default `0` keeps the full
cache. Clips beyond a configured window pack their positional data during transcription.
