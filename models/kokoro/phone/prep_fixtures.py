"""Build the kokoro-phone fixture files and the PyTorch reference audio (runs on the x86 build host, board kokoro env).

Front end = misaki through KPipeline(lang_code='a', model=False), exactly as the reference and the other Kokoro lanes:
  ids = [0] + [vocab[p] for p in phonemes if known] + [0];  style row = len(phonemes) - 1 (pack af_heart).
Writes <out>/{timed,warm,quality}.tsv (id, style_row, n_ids, ids, text), <out>/af_heart.f32 ([510,256] float32),
and with --ref: reference PCM (kokoro 0.9.4 KModel fp32 CPU, torch.manual_seed(seed) per request) as
<out>/ref-s<seed>/<id>.f32 for the timed and quality sets.
"""
import argparse, json, os, sys, time
import numpy as np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--assets", required=True, help="prepared hexgrad/Kokoro-82M snapshot (board prepare_assets)")
    ap.add_argument("--board", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--n-timed", type=int, default=10)
    ap.add_argument("--ref", default="", help="comma list of seeds for reference PCM, e.g. 0,1")
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--bench-fixtures", default="", help="multimodal tests/fixtures/speech dir: adds lc (open-en first --n-lc, the LC-2.1 "
                    "pool) and qf (quality-fleurs-en first --n-qf, the Kokoro quality set)")
    ap.add_argument("--n-lc", type=int, default=80)
    ap.add_argument("--n-qf", type=int, default=100)
    ap.add_argument("--ref-sets", default="timed,quality", help="sets that get reference PCM")
    ap.add_argument("--set", action="append", default=[], help="NAME=JSONL: process only these sets (e.g. the "
                    "kokoro-100 fixture set); fixtures_meta goes to fixtures_meta-NAME.json")
    a = ap.parse_args()
    import torch
    from kokoro import KPipeline
    torch.set_num_threads(a.threads)
    os.makedirs(a.out, exist_ok=True)
    cfg = json.load(open(os.path.join(a.assets, "config.json")))
    vocab = cfg["vocab"]
    pipe = KPipeline(lang_code="a", repo_id="hexgrad/Kokoro-82M", model=False)
    pack = torch.load(os.path.join(a.assets, "voices", "af_heart.pt"), weights_only=True).numpy().reshape(-1, 256)
    pack.astype("<f4").tofile(os.path.join(a.out, "af_heart.f32"))
    fx = lambda f: [json.loads(l) for l in open(os.path.join(a.board, "fixtures", f)) if l.strip()]
    sets = {"timed": fx("load-en.jsonl")[: a.n_timed], "warm": fx("tuning-en.jsonl")[:2], "quality": fx("quality-en-v1.jsonl")}
    if a.set:
        sets = {kv.split("=", 1)[0]: [json.loads(l) for l in open(kv.split("=", 1)[1]) if l.strip()] for kv in a.set}
    elif a.bench_fixtures:
        bx = lambda f: [json.loads(l) for l in open(os.path.join(a.bench_fixtures, f)) if l.strip()]
        sets["lc"] = bx("open-en.jsonl")[: a.n_lc]
        sets["qf"] = bx("quality-fleurs-en.jsonl")[: a.n_qf]
    meta = {}
    rows_by_set = {}
    for name, items in sets.items():
        rows = []
        for it in items:
            segs = list(pipe(it["text"], voice=None, speed=1.0))
            if len(segs) != 1:
                print(f"WARNING {it['id']}: {len(segs)} segments; using the first", file=sys.stderr)
            ps = segs[0].phonemes
            ids = [0] + [vocab[p] for p in ps if vocab.get(p) is not None] + [0]
            rows.append({"id": it["id"], "row": len(ps) - 1, "ids": ids, "text": it["text"], "phonemes": ps,
                         "segments": len(segs)})
        with open(os.path.join(a.out, f"{name}.tsv"), "w") as f:
            for r in rows:
                f.write("%s\t%d\t%d\t%s\t%s\t%s\n" % (r["id"], r["row"], len(r["ids"]), " ".join(map(str, r["ids"])),
                                                      r["text"].replace("\t", " ").replace("\n", " "), r["phonemes"]))
        rows_by_set[name] = rows
        meta[name] = [{k: r[k] for k in ("id", "row", "phonemes", "segments")} | {"n_ids": len(r["ids"])} for r in rows]
    json.dump(meta, open(os.path.join(a.out, "fixtures_meta.json" if not a.set else "fixtures_meta-%s.json" % "-".join(sorted(sets))), "w"), indent=1)
    print({k: len(v) for k, v in rows_by_set.items()})
    if not a.ref:
        return
    from kokoro import KModel
    model = KModel(repo_id="hexgrad/Kokoro-82M", config=os.path.join(a.assets, "config.json"),
                   model=os.path.join(a.assets, "kokoro-v1_0.pth")).eval()
    for seed in [int(s) for s in a.ref.split(",")]:
        d = os.path.join(a.out, f"ref-s{seed}")
        os.makedirs(d, exist_ok=True)
        for name in a.ref_sets.split(","):
            for r in rows_by_set[name]:
                torch.manual_seed(seed)
                t0 = time.perf_counter()
                with torch.inference_mode():
                    out = model.forward_with_tokens(torch.tensor([r["ids"]], dtype=torch.long),
                                                    torch.from_numpy(pack[r["row"]].copy()).reshape(1, 256), 1.0)
                ref = (out[0] if isinstance(out, tuple) else out).squeeze().numpy().astype("<f4")
                ref.tofile(os.path.join(d, r["id"] + ".f32"))
                print(json.dumps({"seed": seed, "id": r["id"], "samples": len(ref), "s": time.perf_counter() - t0}), flush=True)


if __name__ == "__main__":
    main()
