# models/sano/cuda: the "cuda-sano" backend of the shared "sano" plugin (GPL build only)

SanoTTS weights and the eSpeak-ng front end are GPL-3.0, so everything under models/sano is part of the Multimodal.cpp
**GPL distribution** only (`MM_GPL=ON`). The CPU, CUDA, HIP and ARM backends share the plugin in `models/sano/`.

- `plugin_cuda.cc`: the backend behind multimodal.h (`vc::sano::load_cuda`, lanes.json backend `cuda-sano`): host
  front-end threads, one GPU thread draining every queued unit into one ragged batch, urgent first stream units,
  cancellation, MM_ERR_OVERLOADED on `max_queue`, one DONE per request.
- `backend.cmake`: adds the backend to `mm_model_sano` in CUDA builds (and builds `sano_cli`, `sano_server`).
- `src/frontend.*`: eSpeak-ng -> Piper ids. Port of audio.cpp 44ec8089's Apache-2.0 sanotts front end (attribution in
  the file), so ids match the bar engine exactly. `src/text_modes.h`: reference / production text modes.
- `src/pack.*`, `tools/convert_pack.py`: flat weight pack from the shipped `amy-en-1p46m` package (fp16 blob kept,
  widened exactly to fp32 on load).
- `engine.cu`: the CUDA engine. Ragged cross-request batching, direct FFMA convolutions with fused pre-activation and
  residual/bank epilogues, polyphase ConvTranspose, numpy-order exact mode.
- `src/server.cpp`: the standalone comparison server (A/A reference; host of the competitor arms in `bench/arms/`).
- `src/cli.cpp`: offline render/benchmark driver. `tools/ref_golden.py`: pinned numpy reference goldens.
- `bench/`: ONNX export, ONNX Runtime CUDA and TensorRT baselines, and the publisher’s C runtime baseline.

## Build and serve through multimodal-server (the production form)

```bash
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DMM_GPU=CUDA -DCMAKE_CUDA_ARCHITECTURES=86 \
      -DMM_MODELS=sano -DMM_GPL=ON -DMM_BUILD_SERVER=ON
cmake --build build
python models/sano/cuda/tools/convert_pack.py --package <amy-en-1p46m dir> --output pack/amy
# The published form is one file with the same tensors; "pack" accepts the directory or this GGUF.
python3 tools/sano_pack_to_gguf.py pack/amy sano-amy-f16.gguf
cat > sano.json <<JSON
{"engines": {"gpu0": {"device_kind": "cuda", "lane": "nvidia-rtx3060", "lanes_json": "config/lanes.json"}},
 "models": [{"name": "sano", "backend": "multimodal", "engine": "gpu0", "plugin": "sano", "pack": "pack/amy",
   "options": {"espeak_library": "<espeakng_loader>/libespeak-ng.so", "espeak_data": "<espeakng_loader>/espeak-ng-data",
               "arith": "exact"}, "default_voice": "amy", "max_inflight": 256, "max_queue": 1024}]}
JSON
build/bin/multimodal-server --config sano.json --host 127.0.0.1 --port 8140 --allow-no-auth
curl -s localhost:8140/v1/audio/speech -d '{"model":"sano","input":"Hello there.","response_format":"wav"}' -o hi.wav
```

Plugin options (`options`): `arith` exact|fast, `text_mode` reference|production (per request:
`"control": {"text_mode": "production"}`), `max_batch` (64), `max_frames` (16384), `stream_first_frames` (32),
`host_threads` (2), `max_queue` (0 = unlimited), `warmup` (true).

## Standalone build (sano_cli, sano_server, arms)

```bash
cmake -S models/sano/cuda -B build-sano -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=86
cmake --build build-sano
python models/sano/cuda/tools/convert_pack.py --package <amy-en-1p46m dir> --output pack/amy
build-sano/sano_server --pack pack/amy --espeak-lib <espeakng_loader>/libespeak-ng.so \
    --espeak-data <espeakng_loader>/espeak-ng-data --port 8130 --arith exact
```

- `--arith exact` (default): numpy-reference summation order, 99.86% PCM16-identical to the reference, max 1 LSB.
  `--arith fast` uses FMA in the same FP32 accumulation order.
- `--text-mode reference` (default, single pass like the reference) or `production` (audio.cpp-style chunking);
  per request `"text_mode"`.
- Streaming: `"response_format": "pcm", "stream": true` returns chunked PCM; the first unit is
  `--stream-first-frames` (32) frames, byte-identical to the whole-utterance render.
- Experimental kernels (bit-identical, currently slower): `SANO_FUSED_BANKS=1`, `SANO_MERGED_BANKS=1`.
