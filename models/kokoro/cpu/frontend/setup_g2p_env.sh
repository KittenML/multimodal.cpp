#!/usr/bin/env bash
# Lean, torch-free env for the out-of-process misaki helper (misaki_lite_helper.py). Usage: setup_g2p_env.sh <env dir>
# Needs uv (https://docs.astral.sh/uv/) and network access once; the helper itself never touches the network.
set -euo pipefail
ENV=${1:-envs/g2p}
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
[ -x "$ENV/bin/python" ] || uv venv "$ENV" --python 3.11
uv pip install --python "$ENV/bin/python" --no-deps -r "$HERE/g2p-requirements.lock.txt"
"$ENV/bin/python" - <<'PY'
import sys
sys.modules['torch'] = None
from misaki import en, espeak
g = en.G2P(trf=False, british=False, fallback=espeak.EspeakFallback(british=False), unk='')
print('g2p ok:', g('Hello world.')[0])
PY
