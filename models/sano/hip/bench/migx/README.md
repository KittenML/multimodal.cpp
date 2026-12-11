# SANO-23 HIP competitor arm: KittenML ONNX export on AMD MIGraphX (bench only, never shipped)

- `export_frame.py`: the frame stage + decoder (what the Multimodal.cpp HIP kernels compute) as ONNX, input
  `frame_input [B,67,F]` + `frame_mask [B,1,F]`, output float audio or (`--int16`) PCM16 computed in-graph. It imports
  the module definitions of sano-cuda's masked export `models/sano/cuda/bench/onnx/export_onnx.py` (copy it next to
  this file, or set PYTHONPATH; `convert_pack.py` from `models/sano/cuda/tools/` builds the pack it reads).
- `setup_migx.sh install|export|exportframe|perf`: ROCm 7.2.4 MIGraphX apt packages, CPU torch 2.7.1 for the export,
  `migraphx-driver perf` probes.
- `../migx_backend.cpp`: the executor (build with `-DMM_SANO_HIP_MIGRAPHX=ON`, plugin options
  `{"executor": "migraphx", "migx_dir": DIR, "max_batch_frames": 12288, "tile_frames": 1400}`); everything else (front
  end, host stages, batcher, multimodal-server) is shared with the Multimodal.cpp arm, so the A/B isolates the executor.
  Buckets F 640/768 x B 1/4/16 and F 1536 x B 1/4, compiled once (~15-19 min) into DIR/*.mxr.
