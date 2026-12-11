"""Stage attribution of the pinned Turbo reference on one GPU (TURBO-02 equivalent): T3 / S3Gen / Perth wall time,
T3 per-step time, kernel launches per T3 step and host syncs, from timers plus torch.profiler (HIP or CUDA).
Writes JSON to --out and the profiler's kernel table to --out with .kernels.txt.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import torch

TEXT = ("Hello Jamie. Your reservation is scheduled for Monday at eleven. "
        "Please let us know if you need to change the time.")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--assets", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--threads", type=int, default=4)
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    from chatterbox.tts_turbo import ChatterboxTurboTTS, punc_norm
    from chatterbox.models.s3gen.const import S3GEN_SIL
    m = ChatterboxTurboTTS.from_local(a.assets, device="cuda")
    sync = torch.cuda.synchronize

    def staged(seed):
        torch.manual_seed(seed)
        t0 = time.perf_counter()
        tt = m.tokenizer(punc_norm(TEXT), return_tensors="pt", padding=True, truncation=True).input_ids.to("cuda")
        with torch.inference_mode():
            sp = m.t3.inference_turbo(t3_cond=m.conds.t3, text_tokens=tt, temperature=0.8, top_k=1000, top_p=0.95,
                                      repetition_penalty=1.2)
            sync()
            t1 = time.perf_counter()
            sp = sp[sp < 6561]
            sp = torch.cat([sp, torch.tensor([S3GEN_SIL] * 3, device="cuda")])
            wav, _ = m.s3gen.inference(speech_tokens=sp, ref_dict=m.conds.gen, n_cfm_timesteps=2)
            wav = wav.squeeze(0).detach().cpu().numpy()
            t2 = time.perf_counter()
            m.watermarker.apply_watermark(wav, sample_rate=m.sr)
            t3 = time.perf_counter()
        return {"tokens": int(sp.numel()) - 3, "audio_s": len(wav) / m.sr, "t3_s": t1 - t0, "s3gen_s": t2 - t1,
                "perth_s": t3 - t2, "total_s": t3 - t0, "t3_ms_per_token": 1e3 * (t1 - t0) / max(1, int(sp.numel()) - 3)}

    for s in range(2):
        staged(100 + s)  # warmup
    runs = [staged(s) for s in range(5)]
    res = {"device": torch.cuda.get_device_name(0), "torch": torch.__version__, "hip": torch.version.hip,
           "runs": runs}
    # profiler over one T3 generation: kernels per token and syncs
    from torch.profiler import ProfilerActivity, profile
    torch.manual_seed(0)
    tt = m.tokenizer(punc_norm(TEXT), return_tensors="pt", padding=True, truncation=True).input_ids.to("cuda")
    with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
        with torch.inference_mode():
            sp = m.t3.inference_turbo(t3_cond=m.conds.t3, text_tokens=tt, temperature=0.8, top_k=1000, top_p=0.95,
                                      repetition_penalty=1.2)
        sync()
    ntok = int(sp.shape[1])
    ev = prof.key_averages()
    dev_events = [e for e in ev if getattr(e, "device_type", None) is not None and str(e.device_type).endswith("CUDA")]
    n_kernels = sum(e.count for e in dev_events)
    dev_time_us = sum(getattr(e, "self_device_time_total", getattr(e, "self_cuda_time_total", 0)) for e in dev_events)
    sync_names = ("cudaStreamSynchronize", "hipStreamSynchronize", "cudaMemcpyAsync", "hipMemcpyWithStream",
                  "hipMemcpyAsync", "cudaDeviceSynchronize", "hipDeviceSynchronize", "aten::item",
                  "aten::_local_scalar_dense", "aten::is_nonzero")
    syncs = {e.key: e.count for e in ev if e.key in sync_names}
    launches = {e.key: e.count for e in ev if "LaunchKernel" in e.key or "hipExtModuleLaunchKernel" in e.key
                or "cudaLaunch" in e.key or "hipModuleLaunchKernel" in e.key}
    res["profile"] = {"tokens": ntok, "device_kernels": n_kernels, "kernels_per_token": n_kernels / max(1, ntok),
                      "device_busy_ms": dev_time_us / 1e3, "syncs": syncs, "launch_api_calls": launches}
    Path(a.out).write_text(json.dumps(res, indent=1))
    Path(a.out + ".kernels.txt").write_text(ev.table(sort_by="self_cuda_time_total" if hasattr(ev[0], "self_cuda_time_total")
                                                     else "self_device_time_total", row_limit=40))
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
