"""L3 teacher-forced parity: Multimodal.cpp Kyutai step program vs the moshi reference (B=1).

1. Run the reference generate() eagerly (NO_CUDA_GRAPH=1) and record, per step, the fp32 text
   logits, the state-machine output token and, per depformer sub-step, the fp32 audio logits and
   the sampled token.
2. Replay the same token trajectory through the engine (eager, no graphs), forcing the
   reference's tokens, at batch rows {1, 16} (row 0 is the probe, other rows are copies), and
   compare logits: max |diff|, top-1 agreement, KL(ref || engine) at the sampling temperature.
python -m models.kyutai.tools.parity --out DIR [--fixture 0] [--rows 1 16]
"""
import argparse
import json
import os
from pathlib import Path


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--assets", default="assets/kyutai")
    p.add_argument("--fixtures", default="reference/fixtures/load-en.jsonl")
    p.add_argument("--fixture", type=int, default=0)
    p.add_argument("--rows", type=int, nargs="+", default=[1, 16])
    p.add_argument("--out", required=True)
    a = p.parse_args()
    os.environ["NO_CUDA_GRAPH"] = "1"
    import torch
    import torch.nn.functional as F
    from moshi.models import lm as lm_mod
    from models.kyutai.mm_kyutai.server import load, FIXED
    from models.kyutai.mm_kyutai.engine import KyutaiEngine
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    tts, cond, _ = load(Path(a.assets), "cuda", "bfloat16")
    text = [json.loads(l)["text"] for l in open(a.fixtures)][a.fixture]

    rec = []  # list of ('text'|'audio', logits[V] fp32 cpu, token)
    orig_sample = lm_mod.sample_token

    def rec_sample(logits, use_sampling=False, temp=1.0, top_k=0, top_p=0.0):
        tok = orig_sample(logits, use_sampling, temp, top_k, top_p)
        kind = "text" if logits.shape[-1] != tts.lm.card else "audio"
        rec.append((kind, logits.reshape(-1).float().cpu(), int(tok.reshape(-1)[0])))
        return tok
    lm_mod.sample_token = rec_sample
    fsm_out = []
    orig_process = tts.machine.process

    def rec_process(step, state, token):
        r = orig_process(step, state, token)
        fsm_out.append(r[0])
        return r
    tts.machine.process = rec_process
    torch.manual_seed(1234)
    entries = tts.prepare_script([text], padding_between=FIXED["padding_between"])
    with torch.no_grad(), tts.mimi.streaming(1):
        res = tts.generate([entries], [cond])
    lm_mod.sample_token = orig_sample
    tts.machine.process = orig_process
    steps = []
    i = 0
    while i < len(rec):
        assert rec[i][0] == "text"
        st = {"text_logits": rec[i][1], "text_tok": rec[i][2], "audio": []}
        i += 1
        while i < len(rec) and rec[i][0] == "audio":
            st["audio"].append((rec[i][1], rec[i][2]))
            i += 1
        steps.append(st)
    assert len(steps) == len(fsm_out), (len(steps), len(fsm_out))
    n_steps = len(steps)
    print(f"reference: {n_steps} steps, end_step={res.end_steps}", flush=True)

    report = {"fixture": a.fixture, "n_steps": n_steps, "rows": {}}
    for rows in a.rows:
        eng = KyutaiEngine(tts, cond, b_max=max(rows, 1), buckets=[rows], mimi_tiers=[rows], use_graphs=False)
        eng.reset_all()
        eng.debug_logits = []
        agg = {"text_maxdiff": 0.0, "text_top1": 0, "text_n": 0, "text_kl_sum": 0.0,
               "audio_maxdiff": 0.0, "audio_top1": 0, "audio_n": 0, "audio_kl_sum": 0.0, "audio_kl_max": 0.0}
        T = eng.temp
        for s, st in enumerate(steps):
            n = s
            tb = 128 if n + 1 <= 128 else (256 if n + 1 <= 256 else 500)
            eng.debug_logits.clear()
            eng._main(rows, tb)
            mine = eng.debug_logits[0][1][0].cpu()
            ref = st["text_logits"]
            agg["text_maxdiff"] = max(agg["text_maxdiff"], float((mine - ref).abs().max()))
            agg["text_top1"] += int(mine.argmax() == ref.argmax())
            agg["text_n"] += 1
            agg["text_kl_sum"] += float(F.kl_div(F.log_softmax(mine / T, -1), F.log_softmax(ref / T, -1),
                                                 log_target=True, reduction="sum"))
            eng.text_tok[:rows].fill_(fsm_out[s])
            if st["audio"]:
                forced = torch.tensor([t for _, t in st["audio"]], device=eng.dev).view(1, -1).expand(rows, -1)
                n_cb = len(st["audio"])
                eng.debug_logits.clear()
                eng._depth(rows, n_cb if n_cb < eng.dep_q else None, forced=forced)
                for k, (ref_l, _) in enumerate(st["audio"]):
                    m = eng.debug_logits[k][2][0].cpu()
                    agg["audio_maxdiff"] = max(agg["audio_maxdiff"], float((m - ref_l).abs().max()))
                    agg["audio_top1"] += int(m.argmax() == ref_l.argmax())
                    agg["audio_n"] += 1
                    kl = float(F.kl_div(F.log_softmax(m / T, -1), F.log_softmax(ref_l / T, -1),
                                        log_target=True, reduction="sum"))
                    agg["audio_kl_sum"] += kl
                    agg["audio_kl_max"] = max(agg["audio_kl_max"], kl)
                eng._post(rows, True)
            else:
                eng._post(rows, False)
        agg["text_top1_rate"] = agg["text_top1"] / max(1, agg["text_n"])
        agg["audio_top1_rate"] = agg["audio_top1"] / max(1, agg["audio_n"])
        agg["text_kl_mean"] = agg["text_kl_sum"] / max(1, agg["text_n"])
        agg["audio_kl_mean"] = agg["audio_kl_sum"] / max(1, agg["audio_n"])
        report["rows"][str(rows)] = agg
        print(json.dumps({"rows": rows, **{k: round(v, 6) if isinstance(v, float) else v for k, v in agg.items()}}), flush=True)
        del eng
        torch.cuda.empty_cache()
    (out / "parity.json").write_text(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
