# whisper-turbo, CUDA backend (`vck-cuda`)

Whisper large-v3-turbo inside libmultimodal, served through the C ABI (`core/include/multimodal.h`) and
`multimodal-server`. No Python in the serving path.

- `engine.cu`: one fp16 weight copy; batched encoder (cuBLASLt GEMMs pinned per shape, FlashAttention-2 hdim64);
  continuous-batched decoder (all live beam rows of all windows in one CUDA-graph step per row bucket);
  OpenAI `BeamSearchDecoder`, greedy and best-of sampling on the GPU; split-key cross-attention; batch-invariant
  GEMM families (`VCW_INVARIANT`, default on); one-pass prompt prefill (`VCW_PREFILL`, default on).
- `transcribe.cc`: openai-whisper `transcribe()` (seek loop, `ApplyTimestampRules` segments, temperature fallback,
  compression / log-prob / no-speech thresholds, `condition_on_previous_text`, initial prompt, language detection).
- `plugin_cuda.cc`: `vc::ModelInstance` (`mm_asr_submit`, streams, cancel, metrics); `tokenizer.cc`: detokenizer,
  BPE encoder for prompts, language codes.
- Numerics (X tier / T0): fp16 weights, fp16 GEMM inputs with fp32 accumulation (no fp16 split-K reductions), fp32
  LayerNorm, softmax and log-softmax, exact-erf GELU.

## Build (CUDA host, sm_80+)

```bash
cmake -S . -B build -G Ninja -DMM_GPU=CUDA -DCMAKE_CUDA_ARCHITECTURES=86 "-DMM_MODELS=stub;whisper" -DMM_BUILD_SERVER=ON
# optional: -DMM_WHISPER_FA2_DIR=<flash-attention v2.6.3> -DMM_WHISPER_CUTLASS_DIR=<cutlass v3.5.1> (else fetched)
cmake --build build -j
```

## Pack

```bash
python tools/convert.py --checkpoint large-v3-turbo.pt --out path/to/pack   # needs openai-whisper
```
Writes `whisper.vcw` (weights), `meta.json` (special tokens, suppress set, languages), `vocab.bin`. The first load
times the GEMM candidates once and pins them in `gemm-algos-sm<cc>-lt<ver>.bin` next to the pack.

## Serve

```bash
LD_LIBRARY_PATH=build/lib build/bin/multimodal-server --config server/configs/prod.json --port 8000
```
`server/configs/`: `prod.json` (OpenAI API semantics: language detection, fallback, timestamps),
`bench.json` (benchmark settings: en, beam 5, T=0, no fallback, no timestamps), `bench-greedy.json`.
Set `engines.<id>.lanes_json` to `config/lanes.json` until the built-in table carries whisper-turbo.

Engine environment switches (process-wide): `VCW_INVARIANT` (1, batch-invariant GEMM families), `VCW_PREFILL` (1,
one-pass prompt prefill, bit-identical to token-by-token), `VCW_OVERLAP` (0), opt-ins measured this sprint and not yet
default: `VCW_FUSED_GELU=1` (fc1 + exact-erf GELU in one CUTLASS GEMM, bit-identical output), `VCW_DEC_GEMM=1`
(batch-invariant CUTLASS decode GEMM family, faster at 1-4 slots; same transcripts as cuBLASLt on 5,415 utterances),
`VCW_T1A=1` selects experimental FP16 accumulation in the encoder.

Options (`options` in the model entry): `max_slots` (64 in bench), `max_enc_batch` (4), `graphs`, `host_threads`,
`max_seconds`, `default_language` ("" = detect), `beam_size` (5 or 1), `fallback`, `condition_on_previous_text`,
`segment_timestamps` (`decode` | `window`). Request `control` keys: `temperature_fallback`,
`condition_on_previous_text`, `without_timestamps`, `compression_ratio_threshold`, `logprob_threshold`,
`no_speech_threshold`. Word timestamps: not implemented (fails closed).

## Test

```bash
build/bin/vcw_abi_check --pack path/to/pack --lanes config/lanes.json --golden golden16/golden.jsonl \
  --fixtures dev16.jsonl                       # 16/16 tokens identical to the OpenAI reference, c1 and concurrent
python tools/golden.py ...                     # makes golden16 from the reference
python tools/prod_check.py make-long|ref|serve|compare ...   # long-form / timestamps / fallback / LID parity
python tools/gls_gate.py ...                   # benchmark tooling G-LS gate (5,415 LibriSpeech utterances)
nvcc ... decode_gemm.cu tools/dec_gemm_test.cu # decode GEMM family: bit-identity across tilings + speed vs cuBLASLt
g++ ... tools/tok_test.cc tokenizer.cc -lz     # + tools/tok_check.py: BPE encoder vs tiktoken
```
