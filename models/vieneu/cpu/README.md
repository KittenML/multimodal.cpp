# VieNeu CPU backend

The `vieneu-v3-turbo` plugin synthesizes Vietnamese speech at 48 kHz. This backend uses a Rust SEA-G2P frontend, a batched C++ language model, the native MOSS-Nano codec and Perth marking.

Build with `MM_MODELS="stub;vieneu"`. [convert_pack.py](tools/convert_pack.py) converts the reference ONNX components for the CPU backend. [golden_check.sh](tools/golden_check.sh) runs the backend checks.
