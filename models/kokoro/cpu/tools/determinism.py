"""Determinism gate (engine level): same text + seed must give identical PCM16 bytes across thread counts, across
two engine instances in one process, and across repeated calls. Prints a JSON verdict per text."""
import argparse, hashlib, json, sys
import numpy as np
sys.path.insert(0, __file__.rsplit("/", 1)[0])
from vck import VCK, Frontend


def pcm(x):
    return np.clip(np.rint(x.astype(np.float64) * 32768), -32768, 32767).astype("<i2").tobytes()


ap = argparse.ArgumentParser()
ap.add_argument("--assets", required=True); ap.add_argument("--conv", required=True); ap.add_argument("--lib", required=True)
ap.add_argument("--fixtures", required=True); ap.add_argument("--n", type=int, default=3)
ap.add_argument("--threads", default="1,2,5,10")
a = ap.parse_args()
fe = Frontend(a.assets)
arch, w = a.conv + "/kokoro_fp32_arch.json", a.conv + "/kokoro_fp32.bin"
engines = {int(t): VCK(a.lib, arch, w, threads=int(t)) for t in a.threads.split(",")}
second = VCK(a.lib, arch, w, threads=1)
texts = [json.loads(l)["text"] for l in open(a.fixtures)][: a.n]
ok_all = True
for i, text in enumerate(texts):
    segs = list(fe.segments(text))
    hashes = {}
    for t, eng in list(engines.items()) + [("1-second-instance", second), ("1-repeat", engines[min(engines)])]:
        r = eng.rng(1234)
        b = b"".join(pcm(eng.synth(ids, st, 1.0, r)) for _, ids, st in segs)
        eng.free_rng(r)
        hashes[str(t)] = hashlib.sha256(b).hexdigest()[:16]
    ok = len(set(hashes.values())) == 1
    ok_all &= ok
    print(json.dumps({"text": i, "identical": ok, "sha256_16": hashes}))
print(json.dumps({"determinism_verdict": "PASS" if ok_all else "FAIL"}))
