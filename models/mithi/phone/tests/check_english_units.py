#!/usr/bin/env python3
"""Compare exact publisher unit cases and unchanged controls with two built frontend CLIs.
"""
import argparse
import json
from pathlib import Path
import subprocess
import time

p = argparse.ArgumentParser()
p.add_argument('--baseline', required=True, type=Path)
p.add_argument('--candidate', required=True, type=Path)
p.add_argument('--assets', required=True, type=Path)
p.add_argument('--data', required=True, type=Path)
p.add_argument('--helper', required=True, type=Path)
p.add_argument('--espeak', required=True, type=Path)
p.add_argument('--out', required=True, type=Path, help='new JSONL receipt')
p.add_argument('--timeout', type=float, default=60)
a = p.parse_args()
if a.timeout <= 0: p.error('timeout must be positive')
cases = [json.loads(line) for line in Path(__file__).with_name('english_units.jsonl').read_text(encoding='utf-8').splitlines() if line.strip()]

def call(binary, case):
    args = [str(binary), 'text', '--assets', str(a.assets), '--data', str(a.data), '--helper', str(a.helper),
            '--espeak', str(a.espeak), '--lang', case['lang'], case['text']]
    start = time.monotonic()
    result = {'command': args}
    try:
        proc = subprocess.run(args, capture_output=True, text=True, timeout=a.timeout)
        result['exit'] = proc.returncode
        if proc.returncode != 0:
            result.update(status='NOT RUN', error=f'exit {proc.returncode}: {proc.stderr[-4000:]}')
        else:
            try:
                answer = json.loads(proc.stdout.strip().splitlines()[-1])
                if not isinstance(answer, dict) or not isinstance(answer.get('norm'), str):
                    raise ValueError('missing normalized text in JSON object')
                result.update(status='COMPLETED', norm=answer['norm'])
            except (ValueError, IndexError, TypeError) as e:
                result.update(status='INVALID RESPONSE', error=f'{type(e).__name__}: {e}; stdout tail: {proc.stdout[-1000:]}')
    except (OSError, subprocess.TimeoutExpired) as e:
        result.update(status='NOT RUN', error=f'{type(e).__name__}: {e}')
    result['wall_ms'] = (time.monotonic() - start) * 1000
    return result

failed = False
with a.out.open('x', encoding='utf-8') as f:
    for case in cases:
        baseline = call(a.baseline, case)
        candidate = call(a.candidate, case)  # Always time both variants, including after a failed or broken baseline.
        control = call(a.baseline, {**case, 'text': case['baseline_text']}) if case['check'] == 'mixed' else None
        if control is not None:
            control['quality'] = ('UNASSESSED: comparison control' if control['status'] == 'COMPLETED' else ('FAIL: invalid response' if control['status'] == 'INVALID RESPONSE' else 'NOT RUN'))
        baseline['quality'] = ('UNASSESSED: no publisher reference' if case['publisher_norm'] is None else ('PASS' if baseline.get('norm') == case['publisher_norm'] else 'BROKEN QUALITY')) if baseline['status'] == 'COMPLETED' else ('FAIL: invalid response' if baseline['status'] == 'INVALID RESPONSE' else 'NOT RUN')
        if candidate['status'] != 'COMPLETED':
            candidate['quality'] = 'FAIL: invalid response' if candidate['status'] == 'INVALID RESPONSE' else 'NOT RUN'
        elif case['check'] == 'publisher':
            candidate['quality'] = 'PASS' if candidate['norm'] == case['publisher_norm'] else 'BROKEN QUALITY'
        elif case['check'] == 'mixed':
            candidate['quality'] = ('PASS' if candidate['norm'] == control['norm'] else 'BROKEN QUALITY: mixed boundary') if control['status'] == 'COMPLETED' else 'NOT RUN: mixed control unavailable'
        elif baseline['status'] != 'COMPLETED':
            candidate['quality'] = 'NOT RUN: baseline normalization unavailable for guard'
        else:
            candidate['quality'] = 'PASS' if candidate['norm'] == baseline['norm'] else 'BROKEN QUALITY: changed guard'
        record = {'id': case['id'], 'text': case['text'], 'lang': case['lang'], 'check': case['check'],
                  'publisher_norm': case['publisher_norm'], 'baseline': baseline, 'candidate': candidate, 'baseline_control': control}
        f.write(json.dumps(record, ensure_ascii=False) + '\n'); f.flush()
        failed |= candidate['quality'] != 'PASS'
raise SystemExit(1 if failed else 0)
