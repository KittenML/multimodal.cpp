# models/indic

IndicConformer 600M (ai4bharat/indic-conformer-600m-multilingual @ 2a77d305), CTC head, on RX 7900 XTX (HIP).

- `spec/fastconformer.py` NeMo-equivalent PyTorch FastConformer + language-sliced CTC head, weights read from the
  vendor ONNX initializers. Executable spec and the PyTorch-ROCm competitor arm.
- `spec/parity_cpu.py`, `spec/make_reference.py` CPU parity vs vendor ORT, vendor reference transcripts.
- `tools/make_pack.py` writes the `.vcpk` weight pack (fp32, 2.50 GB); `tools/onnx_inspect.py`, `onnx_consts.py`.
- `hip/indic_engine.cpp` + `kernels/hip/indic/*.h` Multimodal.cpp HIP engine: GPU log-mel frontend (DFT as GEMM),
  dw-striding subsampling, 24 FastConformer layers (fused residual+LayerNorm, flash-style rel-pos attention,
  fused dwconv+Swish), CTC argmax on device; varlen-packed batches (no padding). C ABI in `hip/indic_engine.h`,
  ctypes binding `hip/indic_hip.py`, build `hip/build.sh` (ROCm hosts only).
- `bench/serve.py` serves an arm through the board's unchanged ASR worker; `bench/screen.py` S1 in-process screens;
  `bench/rounds.py` interleaved fresh-process rounds through the benchmark client.
