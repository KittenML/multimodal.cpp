# vck: shared fp32 GPU kernels (conv1d / ConvTranspose1d / persistent LSTM / AdaIN fold)

One source tree for CUDA (sm_70+; sm_6x
compiles) and HIP (gfx11, wave32) through `common/vck_runtime.h`. C ABI: `include/vck/vck.h` (`VCK_ABI_VERSION 1`).

## Guarantees

- **X tier (same precision as the PyTorch reference):** fp32 storage and FFMA arithmetic; no TF32, no fast math, no
  FMA contraction beyond explicit `fmaf` (`-fmad=false` / `-ffp-contract=off`).
- **Batch invariance:** every output element is reduced in one fixed order (input channel ascending, tap ascending)
  that does not depend on B, the tile, the tap mode, the autotune choice or the grid, so a row's bytes are identical
  at B = 1 and B = 64. Split-K (`ksplit`, opt-in) keeps this as long as the same `ksplit` is used for every B.
- **Autotune never changes bytes:** `vck_conv1d_tune` only picks among byte-identical candidates.

## Build

- Engine (CMake, from the repository root): the `vck` target (`multimodal::vck`) is built whenever `MM_GPU` is `CUDA`
  or `HIP`; plugins link it. Device test: `vck_test` (ctest label `gpu`, exit 77 without a device):
  ```bash
  cmake -S . -B build -G Ninja -DMM_GPU=CUDA -DCMAKE_CUDA_ARCHITECTURES=86 -DMM_MODELS=stub
  cmake --build build --target vck vck_test && ctest --test-dir build -R vck_test --output-on-failure
  # HIP: -DMM_GPU=HIP -DCMAKE_HIP_ARCHITECTURES=gfx1100 -DCMAKE_HIP_COMPILER=/opt/rocm/llvm/bin/clang++ -DCMAKE_PREFIX_PATH=/opt/rocm
  ```
- Bench build (no CMake; also builds `vck_test` and the bench-only comparators): `ARCH=86 ./build.sh`, or
  `VCK_HIP=1 ARCH=gfx1100 ./build.sh`. Output in `tools/bench/gpu/build/`. `EXTRA_FLAGS=-D...` for A/B variants.

## Use (see the comments in `include/vck/vck.h`)

1. Pack weights once on the host: `vck_conv1d_pack` (PyTorch Conv1d `[cout][cin][K]`) or `vck_convt1d_pack`
   (ConvTranspose1d `[cin][cout][K]`); upload.
2. Fill a zero-initialised `vck_conv1d_args` (`vck_conv1d_args a{};`): geometry, optional prologue (LeakyReLU,
   Snake, AdaIN-folded affine + Snake/Leaky), epilogue (bias, residual, scale), output strides.
3. At load, per layer shape: `vck_conv1d_tune(&a, stream)` (like cudnnFind).
4. Per request: `vck_conv1d(&a, stream)`; returns 0, or a negative code (-2 = unsupported tap count: fall back).
5. Optional B = 1 latency path for tiny grids: `a.ksplit = vck_conv1d_suggest_ksplit(&a_at_B1)`, workspace of
   `vck_conv1d_ws_floats(&a_at_maxB)` floats in `a.ws`, the same `ksplit` for every B; measure it against 0 once.
6. LSTM: input projection with `vck_conv1d` (K=1, time-major output `y_cstride = 1, y_tstride = ndir*4H`), then
   `vck_lstm_persistent` (H = 256; one launch for the whole sequence).
7. AdaIN + Snake: `vck_adain_fold` then `vck_prologue_apply` (faster than the in-loop prologue on sm_86).

## Supported shapes

- Conv1d stride 1, any dilation and padding; ConvTranspose1d any stride; taps per phase 1, 2, 3, 5, 7, 11.
- cout <= 4 undilated convs use a register sliding-window kernel (Sano/Kokoro conv_post).
- LSTM: H = 256, 1 or 2 directions, variable lengths (pack_padded semantics), any B (groups of 16 rows).

## Platform notes

- HIP under WSL2 on an RX 7900 XTX: `hipLaunchCooperativeKernel` fails; the persistent LSTM then uses a
  plain launch when its grid is at most half the occupancy bound (co-residency is assumed, not guaranteed by the
  runtime: do not run two persistent LSTMs concurrently on one GPU on such nodes). Dynamic LDS is capped at 64 KB.
- The autotune cache and the shared-memory cap are process-wide (first device): one GPU per process.
