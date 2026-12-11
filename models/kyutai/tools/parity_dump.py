"""Reference dump for the C++ plugin's parity tool (ky_cli parity / ky_cli mimi).

Runs the moshi reference generate() eagerly (NO_CUDA_GRAPH=1, B=1) on one fixture and records per step the fp32
text logits, the state-machine output token and per depformer sub-step the fp32 audio logits + sampled token
(the same recording as tools/parity.py). Then decodes the generated codes with the reference Mimi in streaming
mode, one frame per call (fp32), and records the PCM. Files (little endian, raw):
  meta.json, text_logits.f32 [S, Vt], audio_logits.f32 [S, 32, Va], audio_tok.i32 [S, 32] (-9 = not run),
  fsm_out.i32 [S], text_tok.i32 [S], mimi_codes.i32 [T, 32], mimi_pcm.f32 [T * frame_size]
python -m models.kyutai.tools.parity_dump --out DIR [--fixture 0] [--seed 1234]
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
    p.add_argument("--text", default=None)
    p.add_argument("--seed", type=int, default=1234)
    p.add_argument("--out", required=True)
    a = p.parse_args()
    os.environ["NO_CUDA_GRAPH"] = "1"
    import numpy as np
    import torch
    from moshi.models import lm as lm_mod
    from models.kyutai.mm_kyutai.server import load, FIXED
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    tts, cond, _ = load(Path(a.assets), "cuda", "bfloat16")
    text = a.text if a.text is not None else [json.loads(l)["text"] for l in open(a.fixtures)][a.fixture]

    rec = []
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
    torch.manual_seed(a.seed)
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
    assert len(steps) == len(fsm_out)
    S = len(steps)
    Vt = steps[0]["text_logits"].numel()
    Va = tts.lm.card
    tl = np.zeros((S, Vt), np.float32)
    al = np.zeros((S, 32, Va), np.float32)
    at = np.full((S, 32), -9, np.int32)
    ncb = []
    for s, st in enumerate(steps):
        tl[s] = st["text_logits"].numpy()
        for k, (lg, tok) in enumerate(st["audio"]):
            al[s, k] = lg.numpy()
            at[s, k] = tok
        ncb.append(len(st["audio"]))
    tl.tofile(out / "text_logits.f32")
    al.tofile(out / "audio_logits.f32")
    at.tofile(out / "audio_tok.i32")
    np.asarray(fsm_out, np.int32).tofile(out / "fsm_out.i32")
    np.asarray([st["text_tok"] for st in steps], np.int32).tofile(out / "text_tok.i32")

    # Mimi: streaming decode of the generated codes, one frame per call (what the engine does).
    frames = torch.cat(res.frames[tts.delay_steps:], dim=-1)[0, 1:]   # [32, T]
    codes = frames.clamp(min=0).t().contiguous()                        # [T, 32]
    pcm = []
    with torch.no_grad(), tts.mimi.streaming(1):
        for t in range(codes.shape[0]):
            pcm.append(tts.mimi.decode(codes[t].view(1, 32, 1).cuda())[0, 0].float().cpu())
    pcm = torch.cat(pcm).numpy().astype(np.float32)
    codes.cpu().numpy().astype(np.int32).tofile(out / "mimi_codes.i32")
    pcm.tofile(out / "mimi_pcm.f32")
    entries_json = [{"tokens": e.tokens, "text": e.text, "padding": e.padding} for e in entries]
    meta = {"text": text, "seed": a.seed, "steps": S, "vt": Vt, "va": Va, "n_cb": ncb, "end_steps": res.end_steps,
            "mimi_frames": int(codes.shape[0]), "frame_size": int(tts.mimi.frame_size), "entries": entries_json,
            "temp": tts.temp}
    (out / "meta.json").write_text(json.dumps(meta))
    print(json.dumps({k: v for k, v in meta.items() if k not in ("entries", "n_cb")}), flush=True)


if __name__ == "__main__":
    main()
