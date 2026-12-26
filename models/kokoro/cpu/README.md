# Kokoro-82M CPU backend (`cpu-avx2`; `vcn-arm64` on aarch64)

The `kokoro` plugin's CPU backend: the Kokoro graph on the tts08 CPU executor (AVX2/FMA on x86-64-v3, NEON on
arm64), behind `multimodal.h`. fp32, the same precision as the PyTorch reference (X tier). Seeded requests reproduce
the PyTorch CPU reference's noise stream (torch mt19937), so the reference and Multimodal.cpp can be compared sample by
sample. Output bytes do not depend on the thread count or on concurrent requests.

Text front end: pinned misaki G2P in out-of-process helpers (`frontend/misaki_lite_helper.py`, frame protocol over
pipes; misaki falls back to eSpeak-ng, GPL, which therefore never runs inside libmultimodal). No Python runs in the
server process.

## Build (Ubuntu 24.04, from the repository root)

```bash
sudo apt-get install -y build-essential cmake ninja-build libboost-dev nlohmann-json3-dev
cmake --preset cpu-avx2 -DMM_MODELS="stub;kokoro" -DMM_BUILD_SERVER=ON
cmake --build build/cpu-avx2 --target multimodal_core multimodal-server kokoro_cpu_check
```

(`cmake --build build/cpu-avx2` without targets also builds `server/tools/mm_closed_loop.cc`, which does not compile
with GCC 13 at the time of writing; the targets above do not need it.)

## Model pack

```bash
# 1. conversion env (one time; torch is used only here, never by the server or the front end)
uv venv envs/convert --python 3.11
uv pip install --python envs/convert/bin/python torch==2.8.0 numpy==1.26.4 huggingface_hub==0.36.0 --torch-backend cpu
# 2. pinned upstream snapshot (weights, config, the default voice; add more voices/*.pt as needed)
envs/convert/bin/python -c "from huggingface_hub import snapshot_download as s; s('hexgrad/Kokoro-82M', revision='f3ff3571791e39611d31c381e3a41a3af07b4987', local_dir='assets/kokoro', allow_patterns=['kokoro-v1_0.pth', 'config.json', 'voices/af_heart.pt'])"
# 3. graph + fp32 weights (weight_norm folded exactly as torch), then the pack (SHA-256 manifest)
envs/convert/bin/python models/kokoro/cpu/tools/kokoro_convert.py --assets assets/kokoro --out conv/kokoro
envs/convert/bin/python models/kokoro/cpu/tools/make_cpu_pack.py --assets assets/kokoro --conv conv/kokoro --out packs/kokoro-cpu
# 4. torch-free front-end env for the helper processes
models/kokoro/cpu/frontend/setup_g2p_env.sh envs/g2p
```

## Serve

```bash
cat > kokoro-cpu.json <<'EOF'
{"engines": {"cpu": {"device_kind": "cpu", "lane": "cpu-zen2-6c", "lanes_json": "config/lanes.json"}},
 "models": [{"name": "kokoro", "backend": "multimodal", "engine": "cpu", "plugin": "kokoro",
             "pack": "packs/kokoro-cpu", "revision": "f3ff3571791e39611d31c381e3a41a3af07b4987",
             "default_voice": "af_heart",
             "options": {"g2p_cmd": ["envs/g2p/bin/python", "packs/kokoro-cpu/cpu/misaki_lite_helper.py"],
                         "threads": 10, "instances": 10, "g2p_instances": 2},
             "max_inflight": 64, "max_queue": 64, "queue_timeout_ms": 60000}]}
EOF
taskset -c 0-4,6-10 build/cpu-avx2/bin/multimodal-server --config kokoro-cpu.json --host 127.0.0.1 --port 8000 --threads 2 &
until curl -sf http://127.0.0.1:8000/ready > /dev/null; do sleep 1; done
curl -s http://127.0.0.1:8000/v1/audio/speech -H 'Content-Type: application/json' \
  -d '{"model":"kokoro","input":"Hello from Multimodal.cpp.","voice":"af_heart","response_format":"wav","seed":1}' -o hello.wav
```

Options (`options` above): `threads` = OpenMP budget (default: CPUs in the process affinity mask), `instances` =
concurrent executors (default = threads; they share one weight copy and each keeps its own working memory; all but the
first load after the model is ready, and the one that finished last takes the next request), `adaptive` (default true: a
request takes max(1, threads / active requests) threads when each segment starts), `g2p_instances` (default 2), `g2p_langs`
("a" = en-us; "a,b" adds en-gb voices), `warmup` (0: test sentences each executor speaks before the model is ready), `verify_sha256` (true), `default_voice`, `max_input_chars`.

Formats: the plugin emits PCM s16le (or f32 / wav); the server encodes mp3/opus/aac/flac. Cancel (client disconnect)
stops the synthesis before the next graph node (measured 6-7 ms from cancel to the terminal event).

## Checks

```bash
build/cpu-avx2/bin/kokoro_cpu_check --pack packs/kokoro-cpu --lanes config/lanes.json --lane cpu-zen2-6c \
  --texts <fixtures.jsonl> --n 12 --seed 7 --levels 1,4,12 --cancel-ms 300 \
  --options '{"g2p_cmd":["envs/g2p/bin/python","packs/kokoro-cpu/cpu/misaki_lite_helper.py"]}'
# expect: repeat_c1 bytes_equal 12/12, each level bytes_equal_to_c1 12/12, cancel status_cancelled 5/5
python models/kokoro/cpu/tools/g2p_lite_check.py --helper models/kokoro/cpu/frontend/misaki_lite_helper.py \
  --python envs/g2p/bin/python --fixtures <fixtures.jsonl>          # helper == KPipeline(model=False), in a kokoro env
```
