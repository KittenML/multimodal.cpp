#!/usr/bin/env python3
"""Check speed and Qwen speech controls on a running multimodal-server."""

import argparse
import base64
import hashlib
import io
import json
from pathlib import Path
from time import perf_counter
import urllib.error
import urllib.request
import wave

parser = argparse.ArgumentParser(description='Exercise speech request fields on a running CPU server.')
parser.add_argument('server')
parser.add_argument('kind', choices=['stub-tts', 'tone', 'kokoro', 'qwen3-tts-custom', 'qwen3-tts-base'])
parser.add_argument('--out', type=Path, required=True)
parser.add_argument('--reference', type=Path, help='short mono PCM WAV for Qwen Base')
parser.add_argument('--audio-cpp', action='store_true', help='use the audio.cpp legacy instruction key')
args = parser.parse_args()
args.out.mkdir(parents=True, exist_ok=True)
body = {'model': args.kind, 'input': 'The sky is clear today.', 'response_format': 'wav', 'stream': False}
if args.kind.startswith('qwen3-tts-'):
    body.update(language='english', seed=7, temperature=0, max_tokens=64)

rows = {}


def request(name, fields=None, expected_param=None):
    params = dict(body, **(fields or {}))
    req = urllib.request.Request(args.server + '/v1/audio/speech', data=json.dumps(params).encode(),
                                 headers={'Content-Type': 'application/json'})
    start = perf_counter()
    row = {'case': name, 'ok': False}
    try:
        with urllib.request.urlopen(req, timeout=180) as res:
            row['http'] = res.status
            data = res.read()
        with wave.open(io.BytesIO(data)) as wav:
            pcm = wav.readframes(wav.getnframes())
            row.update(rate=wav.getframerate(), channels=wav.getnchannels(), samples=wav.getnframes(),
                       pcm_sha256=hashlib.sha256(pcm).hexdigest()[:16])
        row['ok'] = expected_param is None and row['rate'] == 24000 and row['channels'] == 1 and any(pcm)
        (args.out / f'{name}.wav').write_bytes(data)
    except urllib.error.HTTPError as error:
        details = json.loads(error.read())['error']
        row.update(http=error.code, param=details.get('param'), message=details['message'])
        row['ok'] = error.code == 400 and expected_param is not None and row['param'] == expected_param
    except (EOFError, OSError, wave.Error) as error:
        row['error'] = str(error)
    row['elapsed_s'] = round(perf_counter() - start, 4)
    if row.get('samples'):
        row['audio_s'] = round(row['samples'] / row['rate'], 4)
        row['rtf'] = round(row['elapsed_s'] / row['audio_s'], 4)
    rows[name] = row
    print(json.dumps(row), flush=True)


checks = {}
if args.kind in ('tone', 'kokoro'):
    low, high = (0.25, 4.0) if args.kind == 'tone' else (0.5, 2.0)
    for name, speed in [('normal', 1), ('slow', low), ('fast', high)]:
        request(name, {'speed': speed})
    checks['wav_duration_order'] = rows['slow'].get('samples', 0) > rows['normal'].get('samples', 0) > rows['fast'].get('samples', 0)
    if args.kind == 'kokoro':
        request('kokoro_below_range', {'speed': 0.25}, 'speed')
        request('kokoro_above_range', {'speed': 4}, 'speed')
    request('speech_above_range', {'speed': 4.01}, 'speed')
elif args.kind == 'stub-tts':
    request('default')
    request('unsupported_speed', {'speed': 2}, 'speed')
    request('unsupported_instructions', {'instructions': 'Speak gently.'}, 'instructions')
    request('unsupported_x_vector', {'x_vector_only': True}, 'x_vector_only')
elif args.kind == 'qwen3-tts-custom':
    style = 'Speak quickly and with excitement.'
    legacy_key = 'instruct' if args.audio_cpp else 'instructions'
    request('default')
    request('top_level_instructions', {'instructions': style})
    request('legacy_instructions', {'control': {legacy_key: style}})
    checks['same_pcm_as_legacy'] = rows['top_level_instructions'].get('pcm_sha256') == rows['legacy_instructions'].get('pcm_sha256')
    checks['conditioning_changes_pcm'] = rows['default'].get('pcm_sha256') != rows['top_level_instructions'].get('pcm_sha256')
    request('wrong_type_instructions', {'instructions': 1}, 'instructions')
    request('unsupported_speed', {'speed': 1.5}, 'speed')
else:
    if not args.reference:
        parser.error('--reference WAV is required for Qwen3-TTS Base')
    ref = base64.b64encode(args.reference.read_bytes()).decode()
    request('top_level_x_vector', {'reference_audio_b64': ref, 'x_vector_only': True})
    request('legacy_x_vector', {'reference_audio_b64': ref, 'control': {'x_vector_only_mode': True}})
    checks['same_pcm_as_legacy'] = rows['top_level_x_vector'].get('pcm_sha256') == rows['legacy_x_vector'].get('pcm_sha256')
    request('no_transcript', {'reference_audio_b64': ref, 'x_vector_only': False}, 'reference_text')
    request('conflicting_x_vector', {'reference_audio_b64': ref, 'x_vector_only': False,
                                      'control': {'x_vector_only_mode': True}}, 'x_vector_only')
    request('unsupported_instructions', {'reference_audio_b64': ref, 'instructions': 'Speak gently.'}, 'instructions')

ok = all(row['ok'] for row in rows.values()) and all(checks.values())
print(json.dumps({'summary': 'PASS' if ok else 'FAIL', 'checks': checks}), flush=True)
raise SystemExit(0 if ok else 1)
