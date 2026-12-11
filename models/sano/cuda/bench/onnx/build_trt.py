#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only (Multimodal.cpp GPL build; Sano bench tooling)
"""SANO-23: build TensorRT FP32 engines (TF32 cleared) from the KittenML Sano ONNX export.

  python build_trt.py --onnx-dir DIR --out DIR [--p0 ROWS,FRAMES] [--p1 ROWS,FRAMES] [--opt-level 5]

sano_duration.plan: one profile, B 1..64, N 1..1024 tokens.
sano_acoustic.plan: profile 0 B 1..ROWS, F 1..FRAMES (opt at ROWS/2 x 640); profile 1 for long rows.
"""
import argparse
import json
import time
from pathlib import Path

import tensorrt as trt


def build(onnx_path, out_path, profiles, opt_level, workspace_gb, log):
    logger = trt.Logger(trt.Logger.WARNING)
    builder = trt.Builder(logger)
    net = builder.create_network(0)
    parser = trt.OnnxParser(net, logger)
    if not parser.parse(Path(onnx_path).read_bytes()):
        raise SystemExit("parse failed: " + "; ".join(str(parser.get_error(i)) for i in range(parser.num_errors)))
    cfg = builder.create_builder_config()
    cfg.clear_flag(trt.BuilderFlag.TF32)                 # X tier: plain fp32, no TF32 tensor cores
    for f in ("FP16", "BF16", "INT8", "FP8"):
        if hasattr(trt.BuilderFlag, f):
            cfg.clear_flag(getattr(trt.BuilderFlag, f))
    cfg.builder_optimization_level = opt_level
    cfg.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, int(workspace_gb * (1 << 30)))
    for shapes in profiles:
        p = builder.create_optimization_profile()
        for name, (mn, op, mx) in shapes.items():
            p.set_shape(name, mn, op, mx)
        cfg.add_optimization_profile(p)
    t0 = time.time()
    blob = builder.build_serialized_network(net, cfg)
    if blob is None:
        raise SystemExit("build failed: " + str(onnx_path))
    Path(out_path).write_bytes(bytes(blob))
    log.append({"plan": str(out_path), "build_s": round(time.time() - t0, 1), "bytes": len(bytes(blob))})


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--onnx-dir", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--p0", default="32,1024")
    ap.add_argument("--p1", default="4,4096")
    ap.add_argument("--opt-level", type=int, default=5)
    ap.add_argument("--workspace-gb", type=float, default=4.0)
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    log = []
    src = Path(a.onnx_dir)
    build(src / "sano_duration.onnx", out / "sano_duration.plan",
          [{"ids": ((1, 1), (16, 256), (64, 1024)), "feats": ((1, 3, 1), (16, 3, 256), (64, 3, 1024)),
            "mask": ((1, 1, 1), (16, 1, 256), (64, 1, 1024))}], a.opt_level, a.workspace_gb, log)
    profs = []
    for spec, nmax in ((a.p0, 512), (a.p1, 1024)):
        if not spec:
            continue
        rows, frames = (int(v) for v in spec.split(","))
        orow, ofr = max(1, rows // 2), min(frames, 640)
        on = min(nmax, 256)
        profs.append({
            "ids": ((1, 1), (orow, on), (rows, nmax)),
            "tok_feats": ((1, 2, 1), (orow, 2, on), (rows, 2, nmax)),
            "tok_mask": ((1, 1, 1), (orow, 1, on), (rows, 1, nmax)),
            "frame_tok": ((1, 1), (orow, ofr), (rows, frames)),
            "frame_feats": ((1, 3, 1), (orow, 3, ofr), (rows, 3, frames)),
            "frame_mask": ((1, 1, 1), (orow, 1, ofr), (rows, 1, frames)),
        })
    build(src / "sano_acoustic.onnx", out / "sano_acoustic.plan", profs, a.opt_level, a.workspace_gb, log)
    rep = {"tensorrt": trt.__version__, "tf32": False, "fp16": False, "opt_level": a.opt_level, "p0": a.p0,
           "p1": a.p1, "plans": log}
    (out / "build-report.json").write_text(json.dumps(rep, indent=1) + "\n")
    print(json.dumps(rep))


if __name__ == "__main__":
    main()
