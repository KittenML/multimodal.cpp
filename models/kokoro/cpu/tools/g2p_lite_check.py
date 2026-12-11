"""Equality check: misaki_lite_helper.py (out of process, no torch) vs KPipeline(model=False) (in process, the
reference front end). Every text's phoneme chunks must be identical. Texts: the first --n board fixtures, every
quality fixture, and --long synthetic long texts (several fixtures joined by spaces and newlines) that exercise the
510-phoneme waterfall and the newline split.

  python g2p_lite_check.py --helper .../misaki_lite_helper.py --n 2000 --long 200
"""
import argparse, json, os, random, struct, subprocess, sys, time


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--helper", required=True)
    ap.add_argument("--python", default=sys.executable)
    ap.add_argument("--fixtures", default="reference/fixtures/open-en.jsonl")
    ap.add_argument("--quality", default="./tests/fixtures/speech/quality-fleurs-en.jsonl")
    ap.add_argument("--n", type=int, default=2000)
    ap.add_argument("--long", type=int, default=200)
    ap.add_argument("--lang", default="a")
    a = ap.parse_args()
    rows = [json.loads(l)["text"] for l in open(a.fixtures) if l.strip()]
    texts = rows[: a.n]
    if os.path.exists(a.quality):
        texts += [json.loads(l)["text"] for l in open(a.quality) if l.strip()]
    rnd = random.Random(7)
    for _ in range(a.long):
        k = rnd.randint(4, 14)
        parts = rnd.sample(rows, k)
        seps = [rnd.choice([" ", " ", " ", "\n", "\n\n"]) for _ in parts]
        texts.append("".join(p + s for p, s in zip(parts, seps)))
    env = dict(os.environ, MM_KOKORO_G2P_LANGS=a.lang)
    p = subprocess.Popen([a.python, a.helper], stdin=subprocess.PIPE, stdout=subprocess.PIPE, env=env)

    def read_frame():
        (n,) = struct.unpack("<I", p.stdout.read(4))
        return json.loads(p.stdout.read(n).decode("utf-8"))

    hello = read_frame()
    from kokoro import KPipeline
    pipe = KPipeline(lang_code=a.lang, repo_id="hexgrad/Kokoro-82M", model=False)
    same = diff = 0
    t_helper = 0.0
    first_diff = []
    for i, t in enumerate(texts):
        ref = [r.phonemes for r in pipe(t)]
        b = json.dumps({"id": i + 1, "lang": a.lang, "text": t}, ensure_ascii=False).encode("utf-8")
        t0 = time.perf_counter()
        p.stdin.write(struct.pack("<I", len(b)) + b)
        p.stdin.flush()
        got = read_frame()
        t_helper += time.perf_counter() - t0
        if got.get("error") is None and got["chunks"] == ref:
            same += 1
        else:
            diff += 1
            if len(first_diff) < 5:
                first_diff.append({"i": i, "text": t[:120], "ref": ref[:3], "got": got.get("chunks", [])[:3], "error": got.get("error")})
    p.stdin.close()
    p.wait(timeout=30)
    multi = sum(1 for t in texts if len([r for r in pipe(t)]) > 1)
    print(json.dumps({"event": "g2p_lite_check", "helper": hello.get("versions"), "texts": len(texts),
                      "multi_chunk_texts": multi, "identical": same, "different": diff,
                      "helper_ms_per_text": round(1000 * t_helper / max(1, len(texts)), 2), "first_diffs": first_diff}))
    return 0 if diff == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
