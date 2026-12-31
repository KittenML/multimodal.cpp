# Mithi v1 Flash on CUDA: `models/mithi/cuda`

Native C++/CUDA backend of the Multimodal.cpp `mithi` plugin (shared plugin files: `the shared plugin layout`).
No Python in the serving path: the text front end (Maya normaliser, misaki/espeak-ng G2P, SentencePiece) runs in
out-of-process helpers (the native `mithi_fe_native`, `models/mithi/phone`; GPL espeak-ng stays in a further process).
Precision: X tier (fp32 storage and arithmetic, TF32 off, no fast-math); the writer's bf16 checkpoint weights are
stored as bf16 and widened exactly in registers.

```
text -> front-end helper (process) -> prefill: IndicBERT + writer encoder + cross K/V (ragged batch)
     -> batched KV-cached writer step, up to 64 rows, CUDA graph per row bucket, on-device sampler
     -> decoder thread: decode (host, numpy.interp semantics) -> Kokoro text encoder (vck conv + persistent LSTM)
        -> iSTFTNet decoder + generator (vck conv family), SineGen noise = torch's Philox draws, cuFFT stft/istft
     -> PCM s16le 24 kHz (pieces joined with 0.15 s silence, clip, rint(x * 32768): Mithi.synthesize and benchmark transport)
```

## Files
| File | What |
|---|---|
| `mc_model.{h,cu}` | `Model` (VCMP pack -> device), `Writer` (prefill, step graphs, poll), `Decoder` (per-thread stream + buffers), `host_decode` |
| `mc_engine.cc` | `mithi::create_cuda_engine`: helper pool, writer thread, decoder threads, cancellation, request assembly |
| `../../../kernels/gpu/mithi/mk.{h,_kernels.cu}` | GPU kernels: fixed-order GEMM/GEMV (batch-invariant), attention, sampler, SineGen, STFT glue |
| `tools/convert_pack.py` | publisher assets -> `mithi.vcmp` (fp32, weight norm folded) + reference goldens (hooks only read tensors) |
| `tools/mithi_cuda_cli.cc` | `teacher` (decoder parity on reference codes), `run` (full engine, PCM + codes), `wbench` (writer step) |
| `tools/parity.py`, `tools/golden_check.sh` | code identity + PCM SNR vs goldens; the PLUGIN READY test |
| `deploy/server-rtx3060.json` | multimodal-server config template |
| `proto/` | earlier implementation PyTorch-hosted prototype (parity reference only, not built) |

## Build, pack, run (RTX 3060 host, CUDA 12.8)
```bash
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DMM_GPU=CUDA -DCMAKE_CUDA_ARCHITECTURES=86 \
  -DMM_MODELS="stub;mithi" -DMM_BUILD_SERVER=ON && ninja -C build mithi_cuda_cli multimodal-server
# pack (once per model revision; needs the reference env torch 2.8.0+cu128)
<ref-python> models/mithi/cuda/tools/convert_pack.py --assets <mithi assets @01716823> \
  --out packs/mithi/mithi.vcmp --golden-fixtures tests/fixtures/speech/load-en.jsonl --golden-n 24 --golden-out golden
models/mithi/cuda/tools/golden_check.sh build packs/mithi/mithi.vcmp golden <assets> <front-end python>
python3 tools/get_model.py mithi --backend cuda
build/bin/multimodal-server --config packs/mithi/cuda/server.json --port 8000
curl -s -o out.pcm -H 'Content-Type: application/json' http://127.0.0.1:8000/v1/audio/speech \
  -d '{"model":"mithi","input":"Hello there.","voice":"charvi","language":"en","response_format":"pcm","seed":0}'
```

The converter disables TF32 for both CUDA matmul and cuDNN to produce FP32 reference audio.
Plugin options (`options` in the server model entry): `assets`, `helpers` (front-end processes, default 2),
`helper_python` + `helper_script` (run the Python reference front end instead of the native one), `decoder_threads` (2), `check_every` (writer host poll interval in steps, 4), `graphs` (true),
`max_text_bytes`, `max_queue`, `helper_warm` (comma list of languages the front-end helpers load at start; default
English only, so the first request in another language pays ~1.5 s of G2P loading). Env: `MM_MITHI_PROFILE=1` (decoder stage times on stderr), `MM_MITHI_DFT=1` (direct DFT
instead of cuFFT), `MM_MITHI_FP32_WRITER=1` (fp32 weight reads, same results), `MM_MITHI_FUSE=1` (fused LN+GEMV / head
kernels: bit-identical, slower on sm_86).

## Contract
- Same text + seed + voice -> same bytes at any load (batch-invariant kernels; checked c1 vs c64).
- Writer codes equal the reference's except at sampling near-ties; PCM differs from the reference by fp32 rounding
  (different kernels), plus rare +-pi phase flips of the STFT where the reference's own imaginary part is ~0.
- Requests: language (en, hi, bn, gu, kn, ml, mr, or, pa, ta, te), voice (charvi, satvik), seed (default 0).
  Sampling controls other than the shipped settings are refused (`unsupported`).
