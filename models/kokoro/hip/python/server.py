#!/usr/bin/env python3
"""kokoro-hip serving bridge: board /v1/audio/speech protocol (NDJSON/PCM/WAV) over the batched HIP engine.

- G2P: the reference misaki KPipeline (model=False) in a process pool (labelled "python misaki front end").
- Batching: one engine thread; every time the engine is free it takes all queued segments (<= max_batch)
  and runs one batched forward (requests packed along time, per-request InstanceNorm/LSTM state).
- Output conversion identical to the board worker: clip(rint(float64(x)*32768)) -> int16le.
Device host only.
"""
from __future__ import annotations

import argparse
import asyncio
import base64
import hashlib
import json
import os
import queue
import sys
import threading
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from aiohttp import web

sys.path.insert(0, str(Path(__file__).resolve().parent))

_fe = None


def _g2p_init(assets):
    global _fe
    import torch
    torch.set_num_threads(1)
    from kokoro_vc import FrontEnd
    _fe = FrontEnd(assets)


def _g2p(text):
    return [(ps, ids, ref) for ps, ids, ref in _fe.segments(text)]


def pcm16(a: np.ndarray) -> bytes:
    if a.ndim != 1 or not a.size or not np.isfinite(a).all():
        raise ValueError('engine produced empty or nonfinite audio')
    return np.clip(np.rint(a.astype(np.float64) * 32768), -32768, 32767).astype('<i2').tobytes()


class Batcher:
    def __init__(self, engine, max_batch):
        self.engine = engine
        self.max_batch = max_batch
        self.q = queue.Queue()
        self.batches = 0
        self.items = 0
        self.busy_s = 0.0
        threading.Thread(target=self.run, daemon=True).start()

    def submit(self, loop, ids, ref, speed, seed):
        fut = loop.create_future()
        self.q.put((loop, fut, ids, ref, speed, seed))
        return fut

    def run(self):
        while True:
            items = [self.q.get()]
            while len(items) < self.max_batch:
                try:
                    items.append(self.q.get_nowait())
                except queue.Empty:
                    break
            t0 = time.perf_counter()
            try:
                res = self.engine.synth([(it[2], it[3], it[4], it[5]) for it in items])
                out = [(pcm16(a), None) for a, _ in res]
            except Exception as e:  # deliver the failure to every waiter
                out = [(None, type(e).__name__ + ': ' + str(e)[:200]) for _ in items]
            self.busy_s += time.perf_counter() - t0
            self.batches += 1
            self.items += len(items)
            for it, (pcm, err) in zip(items, out):
                loop, fut = it[0], it[1]
                loop.call_soon_threadsafe(_resolve, fut, pcm, err)


def _resolve(fut, pcm, err):
    if fut.done():
        return
    if err:
        fut.set_exception(RuntimeError(err))
    else:
        fut.set_result(pcm)


def ndjson(v):
    return (json.dumps(v, separators=(',', ':'), allow_nan=False) + '\n').encode()


class App:
    def __init__(self, a):
        import multiprocessing as mp
        # G2P workers are SPAWNED before the GPU runtime starts: forking a process that already initialised HIP
        # hangs the children and duplicated ~7 GB RSS each under WSL (screen-001 attempt 1).
        self.pool = ProcessPoolExecutor(a.g2p_procs, mp_context=mp.get_context('spawn'), initializer=_g2p_init, initargs=(a.assets,))
        list(self.pool.map(_g2p, ['Warm up the phonemizer.'] * a.g2p_procs))
        from kokoro_vc import Engine
        self.engine = Engine(a.lib, a.weights, arena_mb=a.arena_mb)
        self.engine.set_microbatch(a.microbatch)
        self.batcher = Batcher(self.engine, a.max_batch)
        self.sample_rate = 24000
        self.identity = {'model': a.model_name, 'model_revision': 'f3ff3571791e39611d31c381e3a41a3af07b4987',
                         'engine_version': 'multimodal-kokoro-hip@' + a.commit, 'runtime_package': 'multimodal-kokoro-hip',
                         'device': 'hip:0', 'quant': 'none', 'dtype': 'float32', 'weight_storage': 'float32',
                         'language_frontend': 'misaki (kokoro 0.9.4 KPipeline G2P, python process pool)',
                         'max_batch': a.max_batch, 'microbatch': a.microbatch, 'g2p_procs': a.g2p_procs}
        self.pending = 0
        self.completed = 0
        self.failed = 0

    def settings(self, s):
        if s.keys() - {'voice', 'speed'}:
            raise ValueError('unsupported generation setting')
        if s.get('voice', 'af_heart') != 'af_heart':
            raise ValueError('voice must match the loaded voice')
        sp = s.get('speed', 1.0)
        if type(sp) not in (int, float) or not 0.5 <= sp <= 2.0:
            raise ValueError('speed must be between 0.5 and 2')
        return {'voice': 'af_heart', 'speed': sp}

    def validate(self, body):
        allowed = {'model', 'input', 'voice', 'seed', 'stream', 'response_format', 'sample_rate', 'channels', 'encoding', 'settings', 'speed'}
        if not isinstance(body, dict) or body.keys() - allowed:
            raise ValueError('unsupported request field')
        if body.get('model') != self.identity['model']:
            raise ValueError('model does not match the loaded model')
        if not isinstance(body.get('input'), str) or not body['input'].strip() or len(body['input']) > 100_000:
            raise ValueError('input must be nonempty text <= 100000 chars')
        if body.get('sample_rate', 24000) != 24000 or body.get('channels', 1) != 1 or body.get('encoding', 'pcm_s16le') != 'pcm_s16le':
            raise ValueError('only 24 kHz mono pcm_s16le')
        seed = body.get('seed', 0)
        if type(seed) is not int or not 0 <= seed < 2 ** 32:
            raise ValueError('seed must be an integer in [0, 2**32)')
        settings = dict(body.get('settings', {}) or {})
        for f in ('voice', 'speed'):
            if f in body:
                settings[f] = body[f]
        for k in ('model_revision', 'engine_version', 'dtype', 'quant'):
            if k in settings and settings.pop(k) != self.identity[k]:
                raise ValueError('requested identity differs')
        fmt = body.get('response_format', 'ndjson' if body.get('stream', True) else 'wav')
        if fmt not in ('ndjson', 'pcm', 'wav'):
            raise ValueError('response_format must be ndjson, pcm or wav')
        return {'text': body['input'], 'seed': seed, 'settings': self.settings(settings)}, fmt

    async def speech(self, request):
        try:
            spec, fmt = self.validate(await request.json())
        except (ValueError, TypeError, json.JSONDecodeError) as e:
            return web.json_response({'error': {'message': str(e), 'type': 'invalid_request'}}, status=400)
        self.pending += 1
        started = time.perf_counter_ns()
        loop = asyncio.get_running_loop()
        response = None
        try:
            segs = await loop.run_in_executor(self.pool, _g2p, spec['text'])
            if not segs:
                raise RuntimeError('no phonemes')
            speed = float(spec['settings']['speed'])
            futs = [self.batcher.submit(loop, ids, ref, speed, (spec['seed'] * 1000003 + i) & 0xFFFFFFFFFFFFFFFF)
                    for i, (_, ids, ref) in enumerate(segs)]
            headers = {'Cache-Control': 'no-store', 'X-Benchmark-Generation-Mode': 'buffered_segment_batched'}
            digest = hashlib.sha256()
            frames = 0
            parts = []
            if fmt != 'wav':
                headers['Content-Type'] = 'application/x-ndjson' if fmt == 'ndjson' else 'audio/pcm'
                response = web.StreamResponse(headers=headers)
                await response.prepare(request)
                if fmt == 'ndjson':
                    await response.write(ndjson({'type': 'metadata', 'sample_rate': 24000, 'channels': 1, 'encoding': 'pcm_s16le',
                                                 'generation_mode': 'buffered_segment_batched'}))
            for f in futs:
                pcm = await f
                frames += len(pcm) // 2
                digest.update(pcm)
                if fmt == 'wav':
                    parts.append(pcm)
                elif fmt == 'ndjson':
                    await response.write(ndjson({'type': 'audio', 'pcm_b64': base64.b64encode(pcm).decode()}))
                else:
                    await response.write(pcm)
            if fmt == 'wav':
                import io
                import wave
                b = io.BytesIO()
                with wave.open(b, 'wb') as w:
                    w.setnchannels(1); w.setsampwidth(2); w.setframerate(24000); w.writeframes(b''.join(parts))
                response = web.Response(body=b.getvalue(), content_type='audio/wav', headers=headers)
            else:
                if fmt == 'ndjson':
                    await response.write(ndjson({'type': 'final', 'sample_count': frames, 'pcm_sha256': digest.hexdigest(), 'cache': [],
                                                 'effective': {**self.identity, **spec['settings'], 'seed': spec['seed'],
                                                               'generation_mode': 'buffered_segment_batched'},
                                                 'server_queue_ns': time.perf_counter_ns() - started,
                                                 'completion_detection': 'engine_return'}))
                await response.write_eof()
            self.completed += 1
            return response
        except (ConnectionError, asyncio.CancelledError):
            self.failed += 1
            raise
        except Exception:
            self.failed += 1
            if response is not None and response.prepared:
                if fmt == 'ndjson':
                    try:
                        await response.write(ndjson({'type': 'error', 'message': 'generation failed'}))
                        await response.write_eof()
                    except ConnectionError:
                        pass
                return response
            return web.json_response({'error': {'message': 'generation failed'}}, status=500)
        finally:
            self.pending -= 1

    async def health(self, r):
        return web.json_response({'status': 'ready', 'pending': self.pending})

    async def ident(self, r):
        return web.json_response({**self.identity, 'sample_rate': 24000, 'channels': 1, 'encoding': 'pcm_s16le',
                                  'generation_mode': 'buffered_segment_batched', 'concurrency_mode': 'batched_engine',
                                  'model_instances': 1, 'output_cache': False})

    async def models(self, r):
        return web.json_response({'object': 'list', 'data': [{'id': self.identity['model'], 'object': 'model'}]})

    async def metrics(self, r):
        b = self.batcher
        return web.json_response({'pending': self.pending, 'completed': self.completed, 'failed': self.failed,
                                  'batches': b.batches, 'items': b.items, 'engine_busy_s': round(b.busy_s, 3)})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--lib', required=True)
    ap.add_argument('--weights', required=True)
    ap.add_argument('--assets', required=True)
    ap.add_argument('--model-name', default='hexgrad/Kokoro-82M')
    ap.add_argument('--commit', default='unknown')
    ap.add_argument('--max-batch', type=int, default=64)
    ap.add_argument('--microbatch', type=int, default=8)
    ap.add_argument('--g2p-procs', type=int, default=4)
    ap.add_argument('--arena-mb', type=int, default=8192)
    ap.add_argument('--host', default='127.0.0.1')
    ap.add_argument('--port', type=int, default=8000)
    ap.add_argument('--warmup', type=int, default=3)
    a = ap.parse_args()
    app_ = App(a)
    # warm the G2P pool and the engine (rocBLAS kernel selection, arena) before reporting ready
    loop = asyncio.new_event_loop()
    for i in range(a.warmup):
        segs = app_.pool.submit(_g2p, 'Hello there. This is a short warm up sentence number %d for the engine.' % i).result()
        app_.engine.synth([(ids, ref, 1.0, i) for _, ids, ref in segs] * 4)
    loop.close()
    app = web.Application(client_max_size=1 << 20)
    app.router.add_get('/health', app_.health)
    app.router.add_get('/identity', app_.ident)
    app.router.add_get('/v1/models', app_.models)
    app.router.add_get('/metrics', app_.metrics)
    app.router.add_post('/v1/audio/speech', app_.speech)
    web.run_app(app, host=a.host, port=a.port, access_log=None, print=None)


if __name__ == '__main__':
    main()
