"""Multimodal.cpp Kyutai HIP Python-hosted comparison server.

Upstream moshi e6a55d27 host loop, backbone, text sampler and Mimi (exactly the board reference adapter),
with LMGen.depformer_step replaced by the Multimodal.cpp native HIP depformer frame program (kdep v0).
Same HTTP contract, model lock and process-replica pool as the board's reference arm, so the harness and
the comparison are unchanged; only the depformer implementation differs.

Seeds: the request seed is applied to torch (text sampler, as in the reference) and also resets the native
sampler's Philox frame counter, so a request's output depends only on (seed, text) in a fresh process.
"""
from __future__ import annotations

import argparse
import hashlib
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--assets', required=True)
    p.add_argument('--source', required=True)
    p.add_argument('--board', required=True, help='board root (adapters, adapters_native)')
    p.add_argument('--device', choices=['cuda'], default='cuda')
    p.add_argument('--dtype', choices=['bfloat16'], default='bfloat16')
    p.add_argument('--port', type=int, default=8091)
    a = p.parse_args()
    os.environ['HF_HUB_OFFLINE'] = '1'
    sys.path.insert(0, a.board)
    sys.path.insert(0, str(HERE))
    from adapters_native.provenance import verify_source, packages
    verify_source(a.source, 'kyutai')
    from aiohttp import web
    from adapters.worker import create_app
    from adapters_native.kyutai_reference import Backend
    import kdep

    backend = Backend(a.assets, a.device, a.dtype)
    kd = kdep.KDep(backend.tts.lm, temp=backend.tts.temp, top_k=250, seed=0x5EED)
    kdep.install(kd)
    upstream_chunks = backend.chunks

    def chunks(spec, cancelled):
        kd.ctr.fill_((int(spec['seed']) & 0xffffffff) << 24)
        yield from upstream_chunks(spec, cancelled)

    backend.chunks = chunks
    lib = Path(os.environ.get('KDEP_LIB', HERE / 'libkdep.so'))
    backend.identity.update({
        'engine': 'multimodal_kyutai_hip_hybrid_s1',
        'engine_parts': 'upstream moshi host loop/backbone/Mimi + Multimodal.cpp native HIP depformer (kdep v0)',
        'depformer': 'kdep v0: bf16 weights/activations, fp32 accumulate, Philox4x32-10 Gumbel top-k sampler',
        'seed_policy': 'torch_global_seed_per_request_serialized + native sampler counter reset per request',
        'kdep_lib_sha256': hashlib.sha256(lib.read_bytes()).hexdigest(),
        'kdep_src_sha256': hashlib.sha256((HERE / 'kdep.hip').read_bytes()).hexdigest(),
    })
    backend.identity['packages'] = packages()
    web.run_app(create_app(backend), host='127.0.0.1', port=a.port, handler_cancellation=True)


if __name__ == '__main__':
    main()
