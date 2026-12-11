"""Quality capture under load: every fixture x every seed against one running server at concurrency C
(the timed regime, c16), saving PCM16 WAV files and a manifest. Same request body as the board harness.
"""
import argparse, asyncio, base64, hashlib, json, time, wave
from pathlib import Path
import aiohttp


def fixtures(board, n_open, stride):
    rows = [json.loads(l) for l in (board / 'fixtures/quality-en-v1.jsonl').read_text().splitlines() if l.strip()]
    op = [json.loads(l) for l in (board / 'fixtures/open-en.jsonl').read_text().splitlines() if l.strip()]
    rows += op[7::stride][:n_open]
    return [{'id': r['id'], 'text': r['text']} for r in rows]


async def main(a):
    fx = fixtures(Path(a.board), a.n_open, a.stride)
    seeds = [int(s) for s in a.seeds.split(',')]
    jobs = [(f, s) for s in seeds for f in fx]
    out = Path(a.out); (out / 'wav').mkdir(parents=True, exist_ok=False)
    sem = asyncio.Semaphore(a.c)
    man = []
    async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=1800)) as s:
        async def one(f, seed):
            body = {"model": "ResembleAI/chatterbox-turbo", "input": f['text'], "seed": seed, "stream": True,
                    "settings": {"voice": "default", "temperature": 0.8, "top_k": 1000, "top_p": 0.95,
                                 "repetition_penalty": 1.2, "n_predict": 1001}}
            async with sem:
                t = time.perf_counter()
                async with s.post(a.url, json=body) as r:
                    data = await r.read()
                dt = time.perf_counter() - t
            pcm, final = b'', None
            for line in data.splitlines():
                ev = json.loads(line)
                if ev['type'] == 'audio': pcm += base64.b64decode(ev['pcm_b64'])
                elif ev['type'] in ('final', 'error'): final = ev
            name = f"{f['id']}-s{seed}.wav"
            with wave.open(str(out / 'wav' / name), 'wb') as w:
                w.setnchannels(1); w.setsampwidth(2); w.setframerate(24000); w.writeframes(pcm)
            man.append({'id': f['id'], 'text': f['text'], 'seed': seed, 'wav': name, 'samples': len(pcm) // 2,
                        'pcm_sha256': hashlib.sha256(pcm).hexdigest(), 'latency_s': dt,
                        'status': final['type'] if final else 'missing', 'cap_hit': (final or {}).get('cap_hit')})
        t0 = time.perf_counter()
        await asyncio.gather(*[one(f, s) for f, s in jobs])
    (out / 'manifest.jsonl').write_text(''.join(json.dumps(m) + '\n' for m in sorted(man, key=lambda m: (m['seed'], m['id']))))
    (out / 'capture.json').write_text(json.dumps({'url': a.url, 'concurrency': a.c, 'seeds': seeds, 'n_fixtures': len(fx),
        'elapsed_s': time.perf_counter() - t0, 'label': a.label}, indent=1))
    print(json.dumps({'clips': len(man), 'elapsed_s': time.perf_counter() - t0, 'errors': sum(m['status'] != 'final' for m in man)}))


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--url', required=True); p.add_argument('--out', required=True); p.add_argument('--label', required=True)
    p.add_argument('--board', default='reference'); p.add_argument('--c', type=int, default=16)
    p.add_argument('--seeds', default='101,202'); p.add_argument('--n-open', type=int, default=120); p.add_argument('--stride', type=int, default=136)
    asyncio.run(main(p.parse_args()))
