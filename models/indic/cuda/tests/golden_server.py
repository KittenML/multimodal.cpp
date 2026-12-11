"""Golden test of the vck-cuda backend through multimodal-server.

  python models/indic/cuda/tests/golden_server.py --server build/bin/multimodal-server --pack indic.safetensors \
      --fleurs /work/fleurs6 [--lanes-json config/lanes.json] [--make-golden --ref-dir /work/ref6]

Fixtures: the first 4 FLEURS test recordings of hi, bn, ta, te, mr and ur (google/fleurs @ 70bb2e84, prepared by
`tools/fleurs_fixtures.py`), checked by audio sha256. Each is transcribed with the CTC and the RNNT head
(control {"decoder": ...}); the transcript's sha256 must equal golden.json, which holds the vendor reference
(model_onnx.py on ORT CPU EP, FP32, batch 1) for the same clips. Also checks 400 invalid_language and that 8
concurrent requests give the same bytes as sequential ones. Prints PASS / FAIL; exit code 0 only on PASS.
Pack: tools/export_pack.py from the vendor assets (ai4bharat/indic-conformer-600m-multilingual @ 2a77d305).
"""
import argparse
import hashlib
import json
import os
import signal
import subprocess
import sys
import tempfile
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
LANGS = ['hi', 'bn', 'ta', 'te', 'mr', 'ur']


def sha(b):
    return hashlib.sha256(b).hexdigest()


def post(port, path, lang, dec):
    out = subprocess.run(['curl', '-s', '-F', 'model=indic-conformer', '-F', f'language={lang}', '-F',
                          'control={"decoder":"%s"}' % dec, '-F', f'file=@{path}',
                          f'http://127.0.0.1:{port}/v1/audio/transcriptions'], capture_output=True, text=True)
    return json.loads(out.stdout)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--server', required=True)
    ap.add_argument('--pack', required=True)
    ap.add_argument('--fleurs', default='/work/fleurs6')
    ap.add_argument('--lanes-json', default=str(HERE.parents[3] / 'config/lanes.json'))
    ap.add_argument('--golden', default=str(HERE / 'golden.json'))
    ap.add_argument('--port', type=int, default=8791)
    ap.add_argument('--make-golden', action='store_true')
    ap.add_argument('--ref-dir', default='/work/ref6')
    a = ap.parse_args()
    fx = []
    for l in LANGS:
        for line in (Path(a.fleurs) / l / 'test.jsonl').read_text(encoding='utf-8').splitlines()[:4]:
            r = json.loads(line)
            fx.append((r['id'], l, str(Path(a.fleurs) / l / r['audio_path']), r['audio_sha256']))
    if a.make_golden:
        g = {'source': 'vendor model_onnx.py, ORT CPU EP FP32, batch 1 (ref_multi.py --provider cpu)',
             'fixtures': {i: s for i, _, _, s in fx}, 'ctc': {}, 'rnnt': {}}
        for dec in ('ctc', 'rnnt'):
            for l in LANGS:
                ref = json.loads((Path(a.ref_dir) / f'cpu-{dec}-{l}.json').read_text(encoding='utf-8'))['text']
                for i, ll, _, _ in fx:
                    if ll == l:
                        g[dec][i] = sha(ref[i].encode())
        Path(a.golden).write_text(json.dumps(g, indent=1))
        print('golden written', a.golden)
        return
    g = json.loads(Path(a.golden).read_text())
    for i, _, p, s in fx:
        if sha(Path(p).read_bytes()) != g['fixtures'][i]:
            raise SystemExit(f'fixture {i} differs from the pinned audio')
    cfg = {'engines': {'gpu0': {'device_kind': 'cuda', 'device': 0, 'lanes_json': a.lanes_json}},
           'models': [{'name': 'indic-conformer', 'backend': 'multimodal', 'engine': 'gpu0', 'plugin': 'indic-conformer',
                       'pack': a.pack, 'options': {'math': 'f32'}, 'max_inflight': 64, 'max_queue': 64}]}
    with tempfile.NamedTemporaryFile('w', suffix='.json', delete=False) as f:
        json.dump(cfg, f)
    proc = subprocess.Popen([a.server, '--config', f.name, '--host', '127.0.0.1', '--port', str(a.port)],
                            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, start_new_session=True)
    fails = []
    try:
        for _ in range(600):
            try:
                if urllib.request.urlopen(f'http://127.0.0.1:{a.port}/ready', timeout=2).status == 200:
                    break
            except Exception:
                time.sleep(0.2)
        seq = {}
        for dec in ('ctc', 'rnnt'):
            for i, l, p, _ in fx:
                t = post(a.port, p, l, dec).get('text')
                seq[(dec, i)] = t
                if t is None or sha(t.encode()) != g[dec][i]:
                    fails.append(f'{dec} {i}')
        with ThreadPoolExecutor(8) as ex:
            conc = list(ex.map(lambda x: (x, post(a.port, x[2], x[1], 'ctc').get('text')), fx))
        for (i, l, p, _), t in conc:
            if t != seq[('ctc', i)]:
                fails.append(f'concurrent ctc {i}')
        bad = post(a.port, fx[0][2], 'xx', 'ctc')
        if bad.get('error', {}).get('code') != 'invalid_language':
            fails.append('invalid_language')
    finally:
        os.killpg(proc.pid, signal.SIGTERM)
        proc.wait(timeout=60)
        os.unlink(f.name)
    n = 2 * len(fx) + len(fx) + 1
    print(json.dumps({'checks': n, 'failed': fails}))
    print('PASS' if not fails else 'FAIL')
    sys.exit(0 if not fails else 1)


if __name__ == '__main__':
    main()
