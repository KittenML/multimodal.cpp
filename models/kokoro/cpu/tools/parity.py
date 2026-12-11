"""Parity: Multimodal.cpp Kokoro (tts08 executor) vs the PyTorch reference (kokoro 0.9.4 KModel), same ids, style,
seed. Reports per text: sample counts, max |diff|, SNR of the difference, correlation. Runs on the CPU host."""
import argparse, json, sys, time
import numpy as np
import torch

sys.path.insert(0, __file__.rsplit("/", 1)[0])
from vck import VCK, Frontend


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--assets", required=True)
    ap.add_argument("--conv", required=True)
    ap.add_argument("--lib", required=True)
    ap.add_argument("--fixtures", required=True)
    ap.add_argument("--n", type=int, default=8)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--threads", type=int, default=1)
    ap.add_argument("--save", default="")
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    from kokoro import KModel
    model = KModel(repo_id="hexgrad/Kokoro-82M", config=a.assets + "/config.json",
                   model=a.assets + "/kokoro-v1_0.pth").eval()
    fe = Frontend(a.assets)
    eng = VCK(a.lib, a.conv + "/kokoro_fp32_arch.json", a.conv + "/kokoro_fp32.bin", threads=a.threads)
    texts = [json.loads(l)["text"] for l in open(a.fixtures)][: a.n]
    rows = []
    for i, text in enumerate(texts):
        torch.manual_seed(a.seed)
        rng = eng.rng(a.seed)
        refs, cands, durs = [], [], []
        for ps, ids, style in fe.segments(text):
            t0 = time.perf_counter()
            with torch.inference_mode():
                out = model.forward_with_tokens(torch.tensor([ids], dtype=torch.long),
                                                torch.from_numpy(style).reshape(1, 256), 1.0)
            t1 = time.perf_counter()
            ref = out[0].squeeze().numpy() if isinstance(out, tuple) else out.squeeze().numpy()
            cand = eng.synth(ids, style, 1.0, rng)
            t2 = time.perf_counter()
            refs.append(ref); cands.append(cand); durs.append((t1 - t0, t2 - t1))
        eng.free_rng(rng)
        ref = np.concatenate(refs); cand = np.concatenate(cands)
        n = min(len(ref), len(cand))
        d = ref[:n] - cand[:n]
        snr = 10 * np.log10(np.sum(ref[:n] ** 2) / max(np.sum(d ** 2), 1e-30))
        corr = float(np.corrcoef(ref[:n], cand[:n])[0, 1]) if n > 1 else float("nan")
        pcm = lambda x: np.clip(np.round(x.astype(np.float64) * 32768), -32768, 32767).astype(np.int16)
        pcm_eq = float(np.mean(pcm(ref[:n]) == pcm(cand[:n]))) if len(ref) == len(cand) else 0.0
        row = {"i": i, "chars": len(text), "segments": len(refs), "ref_samples": len(ref), "cand_samples": len(cand),
               "max_abs_diff": float(np.max(np.abs(d))), "snr_db": float(snr), "corr": corr,
               "pcm16_equal_frac": pcm_eq, "ref_s": sum(x[0] for x in durs), "cand_s": sum(x[1] for x in durs)}
        rows.append(row)
        print(json.dumps(row), flush=True)
        if a.save:
            np.save(f"{a.save}/ref_{i}.npy", ref); np.save(f"{a.save}/cand_{i}.npy", cand)
    print(json.dumps({"summary": {"n": len(rows), "len_equal": sum(r["ref_samples"] == r["cand_samples"] for r in rows),
                                   "min_snr_db": min(r["snr_db"] for r in rows),
                                   "median_snr_db": float(np.median([r["snr_db"] for r in rows]))}}))


if __name__ == "__main__":
    main()
