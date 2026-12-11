# IndicConformer CPU backend

The x86-64 backend runs the FP32 encoder on ONNX Runtime and exposes CTC and RNNT through the `indic-conformer` plugin. The native C++ frontend computes the NeMo filterbank. CTC uses a reduced language head with a fallback to the full head. RNNT reuses predictor output across blank tokens.

Build with `MM_MODELS="stub;indic"` and supply the ONNX Runtime directory through `MM_INDIC_ORT_ROOT`. The original AI4Bharat weights require Hugging Face access. The converter is [prepare_pack.py](tools/prepare_pack.py), and the CPU ABI check is registered in [backend.cmake](backend.cmake).
