#!/usr/bin/env python3
"""Multimodal.cpp VieNeu-TTS v3 Turbo CPU server.

OpenAI-style POST /v1/audio/speech (pcm/wav, 48 kHz mono s16le), same request fields as the vendor server.
Pipeline per request: vendor text frontend (normalize_to_chunks_v3_with_gaps + phonemize, unchanged) ->
vendor prompt rows/embeddings (unchanged numpy code) -> C++ LM with continuous batching across requests
(libmm_vieneu_cpu.so) -> vendor MOSS-Nano streaming codec ONNX (decode_step, fp32, 1 ORT thread per call)
-> Perth watermark per streamed block (as the vendor) -> PCM16.
Runs in the vendor venv (same frontend/codec/Perth package versions as the bar arm).
"""
import argparse, ctypes, hashlib, json, logging, os, sys, threading, time, uuid, zlib
from pathlib import Path

import numpy as np

log = logging.getLogger('vcvn')
SR = 48000
MODEL_ID = 'vieneu-v3-turbo'


def parse_cpus(s):
    out = []
    for part in s.split(','):
        if '-' in part:
            a, b = part.split('-'); out += list(range(int(a), int(b) + 1))
        elif part:
            out.append(int(part))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--assets', required=True)
    ap.add_argument('--source', required=True)
    ap.add_argument('--pack', required=True)
    ap.add_argument('--lib', required=True)
    ap.add_argument('--port', type=int, default=8093)
    ap.add_argument('--lm-cpus', default='0-4')
    ap.add_argument('--py-cpus', default='6-10')
    ap.add_argument('--max-rows', type=int, default=16)
    ap.add_argument('--max-pos', type=int, default=1024)
    ap.add_argument('--leadin', type=int, default=4)
    ap.add_argument('--block', type=int, default=8)
    ap.add_argument('--codec-threads', type=int, default=1)
    ap.add_argument('--codec-threads-solo', type=int, default=4,
                    help='ORT threads for codec calls while only one request is in flight (0 = off)')
    ap.add_argument('--max-inflight', type=int, default=256, help='admitted requests (running + queued); beyond -> 429')
    a = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format='%(asctime)s %(levelname)s %(name)s: %(message)s')
    os.environ.update(HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1')
    src = Path(a.source)
    sys.path.insert(0, str(src / 'src'))
    sys.path.insert(0, str(src))

    import onnxruntime as ort
    import torch
    torch.set_num_threads(1)
    from vieneu._v3_turbo_engine.onnx_runtime_lite import OnnxV3LiteEngine
    from vieneu_utils.phonemize_text import phonemize_text_with_emotions, normalize_to_chunks_v3_with_gaps
    from vieneu_utils.core_utils import gaps_to_silence, max_expected_frames, pause_pad_samples, strip_encoder_pad_frame
    import perth
    from fastapi import FastAPI, HTTPException
    from fastapi.responses import StreamingResponse, JSONResponse
    from pydantic import BaseModel, Field
    import uvicorn

    root = Path(a.assets)
    vd, cd = root / 'model' / 'onnx_update', root / 'codec'
    # ---- vendor numpy helpers without the vendor ORT LM sessions ----
    lite = OnnxV3LiteEngine.__new__(OnnxV3LiteEngine)
    c = json.loads((vd / 'config.json').read_text(encoding='utf-8'))
    lite.cfg = c; lite.n_vq = int(c['n_vq']); lite.hidden = int(c['hidden_size'])
    lite.audio_pad = int(c['audio_pad_token_id']); lite.tps = int(c['text_prompt_start_token_id'])
    lite.tpe = int(c['text_prompt_end_token_id']); lite.sgs = int(c['speech_generation_start_token_id'])
    lite.ref_slot = int(c['audio_ref_slot_token_id']); lite.default_style_id = int(c.get('default_style_token_id', 16))
    lite.use_speaker_embedding = bool(c.get('use_speaker_embedding', False))
    z = np.load(vd / 'vieneu_v3_heads.npz')
    lite.text_emb = z['text_emb'].astype(np.float32); lite.audio_emb = z['audio_emb'].astype(np.float32)
    lite.xvec_w = z['xvec_w'].astype(np.float32); lite.xvec_b = z['xvec_b'].astype(np.float32)
    lite.xvec_ln_w = z['xvec_ln_w'].astype(np.float32); lite.xvec_ln_b = z['xvec_ln_b'].astype(np.float32)
    lite.xvec_ln_eps = float(z['xvec_ln_eps'])
    from tokenizers import Tokenizer
    lite.tokenizer = Tokenizer.from_file(str(vd / 'tokenizer.json'))
    so = ort.SessionOptions()
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    so.inter_op_num_threads = 1; so.intra_op_num_threads = a.codec_threads
    so.add_session_config_entry('session.intra_op.allow_spinning', '0')
    meta = json.loads((cd / 'codec_browser_onnx_meta.json').read_text(encoding='utf-8'))
    lite._codec_stream_spec = meta['streaming_decode']
    lite.sess_codec_step = ort.InferenceSession(str(cd / 'moss_audio_tokenizer_decode_step.onnx'), so,
                                                providers=['CPUExecutionProvider'])
    lite._codec_step_out_names = [o.name for o in lite.sess_codec_step.get_outputs()]
    style_id = lite._resolve_style_id()

    voices = json.loads((src / 'src/vieneu/assets/voices_v3_turbo.json').read_text(encoding='utf-8'))
    presets = {}
    for name, v in voices.get('presets', {}).items():
        presets[name] = (np.asarray(v['speaker_emb'], np.float32),
                         strip_encoder_pad_frame(np.asarray(v['codes'], np.int64)) if v.get('codes') is not None else None)
        for al in v.get('aliases') or []:
            presets.setdefault(al, presets[name])
    default_voice = voices.get('default_voice')
    anchors = {k: lite._speaker_anchor(v[0]) for k, v in presets.items()}
    wm = perth.PerthImplicitWatermarker()

    # ---- C++ LM ----
    lib = ctypes.CDLL(a.lib)
    lib.vcvn_create.restype = ctypes.c_void_p
    lib.vcvn_create.argtypes = [ctypes.c_char_p, ctypes.POINTER(ctypes.c_int), ctypes.c_int, ctypes.c_int, ctypes.c_int]
    lib.vcvn_submit.restype = ctypes.c_int64
    lib.vcvn_submit.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p, ctypes.c_float,
                                ctypes.c_int, ctypes.c_float, ctypes.c_float, ctypes.c_int, ctypes.c_int, ctypes.c_uint64]
    lib.vcvn_poll.restype = ctypes.c_int
    lib.vcvn_poll.argtypes = [ctypes.c_void_p, ctypes.c_int64, ctypes.c_void_p, ctypes.c_int,
                              ctypes.POINTER(ctypes.c_int), ctypes.c_int]
    lib.vcvn_release.argtypes = [ctypes.c_void_p, ctypes.c_int64]
    lib.vcvn_stats.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_double)]
    lib.vcvn_last_error.restype = ctypes.c_char_p
    cpus = parse_cpus(a.lm_cpus)
    carr = (ctypes.c_int * len(cpus))(*cpus)
    eng = lib.vcvn_create(a.pack.encode(), carr, len(cpus), a.max_rows, a.max_pos)
    if not eng:
        raise SystemExit('vcvn_create failed: ' + lib.vcvn_last_error().decode())
    # Python-side threads (codec, Perth, HTTP) stay on the SMT siblings; the C++ pool pinned itself.
    if a.py_cpus:
        os.sched_setaffinity(0, set(parse_cpus(a.py_cpus)))

    gate = {'n': 0}
    gate_lock = threading.Lock()
    so_mt = ort.SessionOptions()
    so_mt.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    so_mt.inter_op_num_threads = 1
    so_mt.intra_op_num_threads = max(1, a.codec_threads_solo)
    so_mt.add_session_config_entry('session.intra_op.allow_spinning', '0')
    # created after the affinity change, so its ORT pool threads stay on the Python CPUs
    sess_solo = ort.InferenceSession(str(cd / 'moss_audio_tokenizer_decode_step.onnx'), so_mt,
                                     providers=['CPUExecutionProvider']) if a.codec_threads_solo > 0 else None
    spec = lite._codec_stream_spec

    def stream_decode(frames, state):
        """vendor OnnxV3LiteEngine._stream_decode with the session chosen by load (same graph, same math)."""
        sess = sess_solo if (sess_solo is not None and gate['n'] <= 1) else lite.sess_codec_step
        codes = np.asarray(frames, dtype=np.int32)[None]
        feed = {'audio_codes': codes, 'audio_code_lengths': np.array([codes.shape[1]], np.int32)}
        feed.update(state)
        d = dict(zip(lite._codec_step_out_names, sess.run(None, feed)))
        for t in spec['transformer_offsets']:
            state[t['input_name']] = d[t['output_name']]
        for x in spec['attention_caches']:
            state[x['offset_input_name']] = d[x['offset_output_name']]
            state[x['cached_keys_input_name']] = d[x['cached_keys_output_name']]
            state[x['cached_values_input_name']] = d[x['cached_values_output_name']]
            state[x['cached_positions_input_name']] = d[x['cached_positions_output_name']]
        return d['audio'][0].mean(0)[: int(d['audio_lengths'][0])].astype(np.float32)

    def pcm16(x):
        return (np.asarray(x, dtype=np.float32) * 32767).clip(-32768, 32767).astype('<i2').tobytes()

    def gen_chunk_audio(ph, spk, ref, anchor, samp, seed):
        """Yield float32 48 kHz blocks for one text chunk."""
        maxf = min(300, max_expected_frames(ph))
        rows = lite._build_rows(ph, ref, style_id)
        emb = np.ascontiguousarray(lite._embed_rows(rows, anchor)[0], dtype=np.float32)
        anc = np.ascontiguousarray(anchor, dtype=np.float32) if anchor is not None else None
        rid = lib.vcvn_submit(eng, emb.ctypes.data, emb.shape[0], anc.ctypes.data if anc is not None else None,
                              samp['temperature'], samp['top_k'], samp['top_p'], samp['repetition_penalty'], 64,
                              maxf, seed)
        if rid <= 0:
            raise RuntimeError(f'submit failed {rid}')
        out = np.zeros((300, 16), np.int32)
        done = ctypes.c_int(0)
        state = lite._stream_new_state()
        buf = []
        codes_h = hashlib.sha256()
        target = a.leadin
        try:
            while True:
                n = lib.vcvn_poll(eng, rid, out.ctypes.data, 300, ctypes.byref(done), 100)
                if n < 0:
                    raise RuntimeError('poll failed')
                if n:
                    buf.extend(out[:n].astype(np.int64))
                # Fixed block partition (lead-in, then a.block frames, then the remainder): a function of the
                # frame count only, never of timing, so codec/Perth segmentation and the output bytes are
                # identical across runs and batch compositions.
                while len(buf) >= target or (done.value and buf):
                    take = buf[:target]
                    buf = buf[len(take):]
                    codes_h.update(np.asarray(take, np.int32).tobytes())
                    wav = stream_decode(np.stack(take), state)
                    target = a.block
                    if wav.size:
                        yield wav
                if done.value:
                    break
        finally:
            lib.vcvn_release(eng, rid)
            log.info('chunk ph_crc=%08x frames_sha=%s', zlib.crc32(ph.encode()), codes_h.hexdigest()[:16])

    def synth(text, voice, samp, apply_wm=True):
        name = voice or default_voice
        if name not in presets:
            raise HTTPException(400, f"unknown voice '{voice}'")
        spk, ref = presets[name]
        anchor = anchors[name]
        chunks, gaps = normalize_to_chunks_v3_with_gaps(text, max_chars=samp['max_chars'])
        pauses = gaps_to_silence(gaps)
        last_out = None
        for ci, chunk in enumerate(chunks):
            ph = phonemize_text_with_emotions(chunk)
            seed = samp.get('seed')
            seed = (zlib.crc32(chunk.encode()) << 8 | ci) if seed is None else (int(seed) * 1000003 + ci)
            first = True
            for sub in gen_chunk_audio(ph, spk, ref, anchor, samp, seed):
                if first and last_out is not None:
                    pad = pause_pad_samples(last_out, sub, SR, pauses[ci - 1])
                    if pad > 0:
                        yield np.zeros(pad, np.float32)
                first = False
                last_out = sub
                yield wm.apply_watermark(sub, sample_rate=SR) if apply_wm else sub

    # warmup (also first-touch of every weight page)
    t = time.perf_counter()
    for _ in synth('Xin chào.', None, dict(temperature=0.8, top_k=25, top_p=0.95, repetition_penalty=1.2, max_chars=256)):
        pass
    log.info('ready in %.1fs (warmup)', time.perf_counter() - t)

    app = FastAPI()
    identity = {'model': MODEL_ID, 'engine': 'multimodal-vieneu-cpu', 'device': 'cpu',
                'precision': 'backbone fp32 compute / bf16-exact storage; acoustic onnx dynamic-int8 (as reference); codec fp32 onnx',
                'max_rows': a.max_rows, 'lm_cpus': cpus, 'py_cpus': a.py_cpus, 'leadin': a.leadin, 'block': a.block,
                'codec_threads': a.codec_threads, 'codec_threads_solo': a.codec_threads_solo, 'max_inflight': a.max_inflight, 'sampler': 'vendor_offline', 'watermark': 'PerthImplicitWatermarker',
                'pack': a.pack, 'lib': a.lib}

    class SpeechRequest(BaseModel):
        model: str = MODEL_ID
        input: str = Field(min_length=1, max_length=20_000)
        voice: str | None = None
        response_format: str = 'pcm'
        sample_rate: int = SR
        temperature: float = Field(0.8, ge=0.0, le=2.0)
        top_k: int = Field(25, ge=1, le=1024)
        top_p: float = Field(0.95, gt=0.0, le=1.0)
        repetition_penalty: float = Field(1.2, ge=1.0, le=2.0)
        max_chars: int = Field(256, ge=64, le=512)
        seed: int | None = None

    @app.get('/health')
    def health():
        return {'status': 'ok'}

    @app.get('/identity')
    def ident():
        st = (ctypes.c_double * 8)()
        lib.vcvn_stats(eng, st)
        return {**identity, 'stats': {'prefill_s': st[0], 'backbone_s': st[1], 'acoustic_s': st[2], 'ticks': st[5],
                                      'row_frames': st[6], 'prefills': st[7]}}

    @app.get('/v1/models')
    def models():
        return {'object': 'list', 'data': [{'id': MODEL_ID, 'object': 'model', 'owned_by': 'multimodal'}]}

    @app.post('/v1/audio/speech')
    def speech(req: SpeechRequest):
        fmt = req.response_format.lower()
        if fmt not in ('pcm', 'wav') or req.sample_rate != SR:
            raise HTTPException(400, 'only pcm/wav at 48000 Hz')
        if (req.voice or default_voice) not in presets:
            raise HTTPException(400, f"unknown voice '{req.voice}'")
        with gate_lock:
            if gate['n'] >= a.max_inflight:
                raise HTTPException(429, 'server busy', headers={'Retry-After': '1'})
            gate['n'] += 1
        released = [False]

        def release():
            with gate_lock:
                if not released[0]:
                    released[0] = True
                    gate['n'] -= 1
        samp = dict(temperature=req.temperature, top_k=req.top_k, top_p=req.top_p,
                    repetition_penalty=req.repetition_penalty, max_chars=req.max_chars, seed=req.seed)
        rid = 'vc-' + uuid.uuid4().hex[:8]

        def body():
            t0 = time.perf_counter(); n = 0; first = None
            g = synth(req.input, req.voice, samp)
            try:
                if fmt == 'wav':
                    import io, wave
                    h = io.BytesIO()
                    with wave.open(h, 'wb') as w:
                        w.setnchannels(1); w.setsampwidth(2); w.setframerate(SR)
                    yield h.getvalue()
                for ch in g:
                    if first is None:
                        first = time.perf_counter() - t0
                    n += len(ch)
                    yield pcm16(ch)
            finally:
                g.close()
                release()
                tot = time.perf_counter() - t0
                log.info('%s done: ttfa=%s total=%.2fs audio=%.2fs', rid,
                         f'{first * 1000:.0f}ms' if first else '-', tot, n / SR)

        from starlette.background import BackgroundTask
        return StreamingResponse(body(), media_type='audio/pcm' if fmt == 'pcm' else 'audio/wav',
                                 headers={'X-Request-Id': rid, 'X-Sample-Rate': str(SR)},
                                 background=BackgroundTask(release))

    uvicorn.run(app, host='127.0.0.1', port=a.port, log_level='warning')


if __name__ == '__main__':
    main()
