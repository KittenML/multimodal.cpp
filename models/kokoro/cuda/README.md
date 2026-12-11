# Kokoro CUDA backend

The `vck-cuda` backend of the `kokoro` plugin runs Kokoro-82M in FP32. It uses packed execution for the predictor and decoder, shared convolution kernels for the generator and an out-of-process Misaki G2P helper.

Build with `MM_MODELS="stub;kokoro"` and `MM_GPU=CUDA`. [make_pack.py](tools/make_pack.py) builds a pack from a Kokoro snapshot and a list of voices. The `kokoro_abi_check` target checks the native ABI path.
