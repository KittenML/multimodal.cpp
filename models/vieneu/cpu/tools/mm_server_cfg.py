#!/usr/bin/env python3
"""Write a multimodal-server config for the vieneu plugin. usage: mm_server_cfg.py OUT PACK LANES [options-json]"""
import json, sys
out, pack, lanes = sys.argv[1:4]
opts = json.loads(sys.argv[4]) if len(sys.argv) > 4 else {}
import hashlib, os
msha = hashlib.sha256(open(os.path.join(pack, 'manifest.json'), 'rb').read()).hexdigest()
cfg = {"engines": {"cpu": {"device_kind": "cpu", "lanes_json": lanes}},
       "models": [{"name": "vieneu-v3-turbo", "backend": "multimodal", "engine": "cpu", "plugin": "vieneu-v3-turbo",
                   "pack": pack, "options": opts, "sha256": msha, "revision": "61b85e3d937fbbacb387714180e8182823512523", "default_voice": "Hải Đăng",
                   "max_inflight": int(opts.get('workers', 64)), "max_queue": 256, "queue_timeout_ms": 3600000}]}
open(out, 'w').write(json.dumps(cfg, indent=1, ensure_ascii=False))
