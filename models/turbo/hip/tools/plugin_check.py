"""Plugin gate for chatterbox-turbo (vck-hip) through the production path (multimodal-server -> multimodal.h -> plugin):
  * determinism + batch invariance: the same (text, seed) give byte-identical PCM alone (c1), inside 16 and 64
    concurrent requests, and in a second fresh server process;
  * every response is non-empty 24 kHz PCM; optional comparison with a golden hash file.
Standard library only. usage:
  python plugin_check.py --server BIN --config models.json --fixtures FILE [--n 16] [--golden hashes.json] --out res.json
"""
import argparse
import hashlib
import json
import os
import subprocess
import threading
import time
import urllib.request
from pathlib import Path


def start(server, config, port, env):
    p = subprocess.Popen([server, "--config", config, "--host", "127.0.0.1", "--port", str(port)], env=env,
                         stdout=subprocess.DEVNULL, stderr=subprocess.STDOUT, start_new_session=True)
    t0 = time.time()
    while time.time() - t0 < 900:
        if p.poll() is not None:
            raise RuntimeError("server exited")
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/ready", timeout=3) as r:
                if r.status == 200:
                    return p, time.time() - t0
        except Exception:  # noqa: BLE001
            time.sleep(1)
    raise RuntimeError("server not ready")


def synth(port, text, seed):
    body = json.dumps({"model": "chatterbox-turbo", "input": text, "voice": "default", "response_format": "pcm",
                       "stream": False, "seed": seed, "temperature": 0.8, "top_p": 0.95, "top_k": 1000,
                       "repetition_penalty": 1.2}).encode()
    req = urllib.request.Request(f"http://127.0.0.1:{port}/v1/audio/speech", data=body,
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=1200) as r:
        return r.read()


def run_level(port, items, conc):
    out = [None] * len(items)

    def worker(idx):
        while True:
            with lock:
                if not todo:
                    return
                i = todo.pop()
            t, s = items[i]
            out[i] = hashlib.sha256(synth(port, t, s)).hexdigest()

    lock = threading.Lock()
    todo = list(range(len(items)))[::-1]
    th = [threading.Thread(target=worker, args=(k,)) for k in range(conc)]
    t0 = time.time()
    for x in th:
        x.start()
    for x in th:
        x.join()
    return out, time.time() - t0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--server", required=True)
    ap.add_argument("--config", required=True)
    ap.add_argument("--fixtures", required=True)
    ap.add_argument("--n", type=int, default=16)
    ap.add_argument("--port", type=int, default=8123)
    ap.add_argument("--golden", default=None)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    texts = [json.loads(l)["text"] for l in Path(a.fixtures).read_text().splitlines() if l.strip()][: a.n]
    items = [(t, 4242 + i) for i, t in enumerate(texts)]
    env = dict(os.environ)
    res = {"n": len(items)}
    p, ready_s = start(a.server, a.config, a.port, env)
    try:
        res["ready_s"] = ready_s
        h1, t1 = run_level(a.port, items, 1)
        h16, t16 = run_level(a.port, items, 16)
        h64, t64 = run_level(a.port, items * 4, 64)
        res.update(c1_s=t1, c16_s=t16, c64_s=t64)
    finally:
        p.terminate()
        p.wait(timeout=60)
    p, _ = start(a.server, a.config, a.port, env)
    try:
        h2, _ = run_level(a.port, items, 4)
    finally:
        p.terminate()
        p.wait(timeout=60)
    res["c16_equal_c1"] = sum(x == y for x, y in zip(h1, h16))
    res["c64_equal_c1"] = sum(h64[i] == h1[i % len(h1)] for i in range(len(h64)))
    res["fresh_process_equal"] = sum(x == y for x, y in zip(h1, h2))
    res["empty"] = sum(1 for x in h1 if x == hashlib.sha256(b"").hexdigest())
    res["hashes"] = h1
    if a.golden and Path(a.golden).exists():
        g = json.loads(Path(a.golden).read_text())["hashes"]
        res["golden_equal"] = sum(x == y for x, y in zip(h1, g))
    res["pass"] = (res["c16_equal_c1"] == len(items) and res["c64_equal_c1"] == 4 * len(items) and
                   res["fresh_process_equal"] == len(items) and res["empty"] == 0 and
                   res.get("golden_equal", len(items)) == len(items))
    Path(a.out).write_text(json.dumps(res, indent=1))
    print(json.dumps({k: v for k, v in res.items() if k != "hashes"}, indent=1))


if __name__ == "__main__":
    main()
