"""Compare PCM16 from kokoro_cpu_check with the Python reference for identical text and seed.
The native check uses the Multimodal.cpp C ABI and the reference uses KPipeline and the ctypes CPU engine.



  python plugin_parity.py --pcm-dir runs/check1 --n 12 --seed 7 --lib .../libmm_kokoro.so
"""
import argparse, hashlib, json, sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pcm-dir", type=Path, required=True)
    ap.add_argument("--fixtures", default="reference/fixtures/open-en.jsonl")
    ap.add_argument("--n", type=int, default=12)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--assets", default="assets/kokoro")
    ap.add_argument("--conv", default="converted/kokoro")
    ap.add_argument("--lib", required=True)
    ap.add_argument("--board", default="reference")
    ap.add_argument("--threads", type=int, default=4)
    a = ap.parse_args()
    sys.path.insert(0, a.board)
    from adapters.worker import pcm16
    from vck import VCK, Frontend
    fe = Frontend(a.assets)
    eng = VCK(a.lib, a.conv + "/kokoro_fp32_arch.json", a.conv + "/kokoro_fp32.bin", threads=a.threads)
    texts = [json.loads(l)["text"] for l in open(a.fixtures) if l.strip()][: a.n]
    same = 0
    for i, t in enumerate(texts):
        r = eng.rng(a.seed)
        ref = b"".join(pcm16(eng.synth(ids, st, 1.0, r)) for _, ids, st in fe.segments(t))
        eng.free_rng(r)
        got = (a.pcm_dir / f"{i}.pcm").read_bytes()
        eq = ref == got
        same += eq
        print(json.dumps({"i": i, "equal": eq, "ref_bytes": len(ref), "plugin_bytes": len(got),
                          "ref_sha": hashlib.sha256(ref).hexdigest()[:16], "plugin_sha": hashlib.sha256(got).hexdigest()[:16]}))
    print(json.dumps({"event": "plugin_parity", "n": len(texts), "byte_equal": same}))
    return 0 if same == len(texts) else 1


if __name__ == "__main__":
    sys.exit(main())
