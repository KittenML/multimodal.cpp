# Sano CUDA comparison adapters

The standalone `sano_arm_server` target provides an HTTP wrapper for comparison engines. Enable an adapter when configuring [the standalone CUDA build](../CMakeLists.txt).

| Adapter | CMake setting |
|---|---|
| ONNX Runtime CUDA | `SANO_ARMS_ORT_DIR` points to the unpacked GPU release |
| TensorRT | `SANO_ARMS_TRT=ON` |
| Vendor C runtime | `SANO_ARMS_VENDOR_DIR` points to the vendor source checkout |
