# whisper-turbo, CPU backend (`cpu-avx2`): Multimodal.cpp Whisper large-v3-turbo on x86-64

The `whisper-turbo` plugin (`models/whisper/plugin.cc`, shared with the CUDA and HIP backends) loads this backend through `vc::whisper::load_cpu` when lanes.json resolves
`(whisper-turbo, cpu-x86_64, default)` to `cpu-avx2`. Needs AVX2 + FMA + F16C (Zen 2 / Haswell or newer); the
loader checks at run time and fails closed with `MM_ERR_NO_BACKEND` on older CPUs.

Numerics (X tier / "T0"): the checkpoint's fp16 tensors are copied bit-for-bit into a `.vcw` pack, kept in fp16 in
memory and widened exactly to fp32 before every multiply; all arithmetic and accumulation is fp32 (no fast math,
no FP contraction outside explicit FMA intrinsics). Decoding is a port of openai-whisper `transcribe()` @ 86098128.

## Build (Ubuntu 24.04)

```bash
apt-get install -y build-essential cmake ninja-build
# production library: libmultimodal + whisper-turbo (cpu-avx2) + the benchmark shim + multimodal-cli
cmake -S . -B build-vc -G Ninja --preset cpu-avx2 -DMM_MODELS="stub;whisper" -DMM_WITH_TTS08=OFF -DMM_BUILD_TESTS=OFF
ninja -C build-vc                 # build-vc/lib/libmultimodal.so, build-vc/lib/libvcw_cpu_abi_shim.so
# developer tools (standalone engine library, CLI, kernel bench)
cmake -S models/whisper/cpu -B build-whisper -G Ninja -DCMAKE_BUILD_TYPE=Release && ninja -C build-whisper
# one-time pack export (Python env with torch + openai-whisper @ 86098128)
python models/whisper/cpu/tools/export_vcw.py --pt large-v3-turbo.pt --out large-v3-turbo.vcw
```

## Use through multimodal.h

```c
mm_engine_config c = {sizeof c, MM_ABI_VERSION}; c.device_kind = MM_DEVICE_CPU;
c.lanes_json = "config/lanes.json";          /* until the built-in table carries the row */
mm_engine_create(&c, &eng, &err);
mm_model_desc d = {sizeof d}; d.name = "whisper-turbo"; d.pack = "large-v3-turbo.vcw";
d.options_json = "{\"cpus\": \"auto\"}";     /* or "0,1,2,3,4;6,7,8,9,10" = encoder pool ; decoder pool */
mm_model_load(eng, &d, &model, &err);
mm_asr_params p = {sizeof p}; p.model = model; p.audio = wav_bytes; p.audio_len = n; p.input = MM_AUDIO_IN_ENCODED;
p.language = "en";                            /* NULL = detect (extra encoder pass, as upstream) */
p.timestamps = MM_TIMESTAMPS_SEGMENT;         /* NONE = the benchmark configuration (without_timestamps) */
mm_asr_submit(eng, &p, &id, &err);            /* TRANSCRIPT events (one per segment), METRICS, then DONE */
```

Request features: language given or detected; transcribe or translate; beam 1 (greedy) .. 8 (default 5); segment
timestamps (ApplyTimestampRules + the transcribe seek loop that resumes at the last timestamp); any length up to
`max_seconds` (multi-window seek loop); `deadline_ns`; cancellation (stops at the next encoder layer, ~0.15 s, or
decoder step). Fails closed (`MM_ERR_UNSUPPORTED`): temperature > 0 / fallback, prompts, word timestamps.
Input: WAV (16-bit PCM or float32, 16 kHz) or raw PCM s16/f32 at 16 kHz; other containers/rates are decoded by the
front end.

Options (`desc.options_json`): `model`, `cpus` (`auto` = first thread of every physical core in the affinity mask
for the encoder, SMT siblings for the batched decoder), `max_active` (8), `max_seconds` (1800),
`default_language` (`auto`), `beam_size` (5, or 1 for greedy decoding).

## Environment variables

`VCW_KC` / `VCW_MC` (GEMM blocking, 1280 / 300), `VCW_GEMM_NOPACK` (1: read activations in place, no packing pass; 0 restores the packed path, bit-identical output), `VCW_ATTN_IMPL` (1 transposed attention), `VCW_SPIN_US` (pool spin,
300), `VCW_PROFILE=1` (stage timers).
