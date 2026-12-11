"""X3 screen: vck FFMA conv vs cuDNN (fp32 FMA math, tuned by cudnnFind) vs kt2n FFMA vs cuDNN TF32 (descriptive).

One process = one arm over a shape set. Prints one JSON line per (shape, B). With --check, also compares
the arm's output with an fp64 cuDNN reference and records batch invariance (row 0 at B vs B=1).
"""
import argparse
import json
import math
import os
import sys
import time

import torch
import torch.nn.functional as F

import vckpy
from vckpy import ConvArgs, LIB, REF, ptr, stream, time_fn

# (name, cin, cout, lin, K, dil_or_stride, pad, transposed, family)
def shapes(sel):
    S = []
    # Kokoro / Mithi iSTFTNet generator, 7 s utterance (generator input 560 frames at 80 Hz).
    for (C, T, st) in [(256, 5600, "s1"), (128, 33600, "s2")]:
        for K in (3, 7, 11):
            for d in (1, 3, 5):
                S.append((f"kok_{st}_k{K}_d{d}", C, C, T, K, d, d * (K - 1) // 2, 0, "kokoro"))
    S.append(("kok_up1_ct20s10", 512, 256, 560, 20, 10, 5, 1, "kokoro"))
    S.append(("kok_up2_ct12s6", 256, 128, 5600, 12, 6, 3, 1, "kokoro"))
    S.append(("kok_post_k7", 128, 22, 33600, 7, 1, 3, 0, "kokoro"))
    S.append(("kok_dec_k3", 1090, 1024, 560, 3, 1, 1, 0, "kokoro"))
    # Chatterbox Turbo HiFT, 10 s (500 mel frames at 50 Hz).
    for (C, T, st) in [(256, 4000, "s1"), (128, 20000, "s2"), (64, 60000, "s3")]:
        for K in (3, 7, 11):
            for d in (1, 3, 5):
                S.append((f"hift_{st}_k{K}_d{d}", C, C, T, K, d, d * (K - 1) // 2, 0, "turbo"))
    S.append(("hift_up1_ct16s8", 512, 256, 500, 16, 8, 4, 1, "turbo"))
    S.append(("hift_up2_ct11s5", 256, 128, 4000, 11, 5, 3, 1, "turbo"))
    S.append(("hift_up3_ct7s3", 128, 64, 20000, 7, 3, 2, 1, "turbo"))
    # Sano (Piper-style), 5 s at 22.05 kHz: 431 frames.
    S.append(("sano_pre_k7", 192, 192, 431, 7, 1, 3, 0, "sano"))
    S.append(("sano_up0_ct16s8", 192, 96, 431, 16, 8, 4, 1, "sano"))
    S.append(("sano_up1_ct16s8", 96, 48, 3448, 16, 8, 4, 1, "sano"))
    S.append(("sano_up2_ct8s4", 48, 24, 27584, 8, 4, 2, 1, "sano"))
    for (C, T, st) in [(96, 3448, "res0"), (48, 27584, "res1"), (24, 110336, "res2")]:
        for (K, d) in [(3, 1), (3, 2), (5, 2), (5, 6), (7, 3), (7, 12)]:
            S.append((f"sano_{st}_k{K}_d{d}", C, C, T, K, d, d * (K - 1) // 2, 0, "sano"))
    S.append(("sano_post_k7", 24, 1, 110336, 7, 1, 3, 0, "sano"))
    if sel == "all":
        return S
    toks = set(sel.split(","))
    return [s for s in S if s[8] in toks or s[0] in toks]


def lout_of(lin, K, ds, pad, tr):
    if tr:
        return (lin - 1) * ds - 2 * pad + K
    return lin + 2 * pad - ds * (K - 1)


def flops(B, cin, cout, lin, K, ds, pad, tr):
    lo = lout_of(lin, K, ds, pad, tr)
    if tr:
        return 2.0 * B * cin * cout * K * lin  # every input sample meets every tap once
    return 2.0 * B * cin * cout * K * lo


class Case:
    def __init__(self, spec, B, seed=1234):
        name, cin, cout, lin, K, ds, pad, tr, fam = spec
        self.spec = spec
        self.name, self.cin, self.cout, self.lin, self.K, self.ds, self.pad, self.tr = name, cin, cout, lin, K, ds, pad, tr
        self.B = B
        self.lout = lout_of(lin, K, ds, pad, tr)
        g = torch.Generator().manual_seed(seed)
        # row b of x is generated independently of B (row-wise seeds) so B=1 and B=k share row 0 exactly
        xs = []
        for b in range(B):
            gb = torch.Generator().manual_seed(seed * 1000 + b)
            xs.append(torch.randn(cin, lin, generator=gb) * 0.5)
        self.x = torch.stack(xs).cuda().contiguous()
        if tr:
            self.w = (torch.randn(cin, cout, K, generator=g) / math.sqrt(cin * K / ds)).float()
        else:
            self.w = (torch.randn(cout, cin, K, generator=g) / math.sqrt(cin * K)).float()
        self.bias = (torch.randn(cout, generator=g) * 0.1).float().cuda()
        self.wd = self.w.cuda()
        self.y = torch.empty(B, cout, self.lout, device="cuda")

    # --- arms -----------------------------------------------------------------------------
    def torch_fn(self):
        if self.tr:
            return lambda: F.conv_transpose1d(self.x, self.wd, self.bias, stride=self.ds, padding=self.pad)
        return lambda: F.conv1d(self.x, self.wd, self.bias, padding=self.pad, dilation=self.ds)

    def vck_fn(self):
        self.wp = vckpy.pack_convt(self.w, self.ds) if self.tr else vckpy.pack_conv(self.w)
        a = ConvArgs()
        a.x = self.x.data_ptr(); a.x_bstride = self.cin * self.lin
        a.y = self.y.data_ptr(); a.y_bstride = self.cout * self.lout
        a.wp = self.wp.data_ptr(); a.bias = self.bias.data_ptr(); a.res = None; a.res_bstride = 0
        a.out_scale = 1.0
        a.B, a.cin, a.cout, a.lin, a.lout = self.B, self.cin, self.cout, self.lin, self.lout
        a.K, a.dil, a.pad, a.transposed = self.K, self.ds, self.pad, self.tr
        a.pre, a.slope = 0, 0.0
        a.ksplit, a.ws = 0, None
        if KSPLIT and hasattr(LIB, "vck_conv1d_suggest_ksplit"):
            if KSPLIT == "auto":
                a.ksplit = LIB.vck_conv1d_suggest_ksplit(C_byref(a))
            elif KSPLIT == "auto1":  # the B=1 suggestion, kept for every B (what a lane would pin per layer)
                a1 = ConvArgs.from_buffer_copy(a); a1.B = 1
                a.ksplit = LIB.vck_conv1d_suggest_ksplit(C_byref(a1))
            else:
                a.ksplit = int(KSPLIT)
            nws = LIB.vck_conv1d_ws_floats(C_byref(a))
            if nws:
                self.ws = torch.empty(nws, device="cuda")
                a.ws = self.ws.data_ptr()
        self.ksplit = a.ksplit
        self._args = a
        st = stream()
        ap = C_byref(a)
        if TUNE:
            self.choice = LIB.vck_conv1d_tune(ap, st)
            torch.cuda.synchronize()

        def run():
            rc = LIB.vck_conv1d(ap, st)
            if rc != 0:
                raise RuntimeError(f"vck_conv1d rc={rc}")
            return self.y
        return run

    def kt2n_fn(self):
        if REF is None or self.tr:
            return None
        if self.cin % 8 or self.K > 16 or self.ds * (self.K - 1) > 50:
            return None
        self.w_ckc = self.w.permute(1, 2, 0).contiguous().cuda()
        st = stream()

        def run():
            rc = REF.kt2n_conv1d_big(self.x.data_ptr(), self.B, self.cin, self.lin, self.y.data_ptr(), self.cout,
                                     self.lout, self.w_ckc.data_ptr(), self.bias.data_ptr(), self.K, self.ds, self.pad,
                                     0, None, None, None, st)
            if rc != 0:
                raise RuntimeError(f"kt2n rc={rc}")
            return self.y
        return run

    def ggml_fn(self):
        """audio.cpp's CUDA Conv1d lowering (ggml_conv_1d = F32 im2col + mul_mat, + repeat/add bias)."""
        if self.tr:
            return None  # ConvT lowering NOT RUN this sprint
        lib = ggml_lib()
        xh = self.x.cpu().contiguous()
        wh = self.w.contiguous()
        bh = self.bias.cpu().contiguous()
        self.gh = lib.ggml_conv_setup(self.B, self.cin, self.cout, self.lin, self.K, self.ds, self.pad,
                                      xh.data_ptr(), wh.data_ptr(), bh.data_ptr())
        if not self.gh:
            return None
        out = torch.empty(self.B, self.cout, self.lout)

        def run(n=1):
            return lib.ggml_conv_run(self.gh, n)

        def get():
            lib.ggml_conv_get(self.gh, out.data_ptr())
            return out.cuda()
        run.get = get
        return run

    def im2col_fn(self):
        """im2col + one fp32 GEMM (cuBLAS / rocBLAS; TF32 off): the lowering audio.cpp uses, on the vendor BLAS.
        On ROCm this is the MIOpen-free bar (MIOpen's dilated convs fall back to a naive kernel there)."""
        if self.tr:
            return None
        w2 = self.wd.reshape(self.cout, self.cin * self.K)
        x4 = self.x.unsqueeze(2)  # [B, cin, 1, lin]

        def run():
            cols = F.unfold(x4, (1, self.K), dilation=(1, self.ds), padding=(0, self.pad))  # [B, cin*K, lout]
            return torch.addmm(self.bias.unsqueeze(1), w2, cols[0]).unsqueeze(0) if self.B == 1 else \
                torch.baddbmm(self.bias.view(1, -1, 1), w2.expand(self.B, -1, -1), cols)
        return run

    def ref64(self):
        x, w, b = self.x.double(), self.wd.double(), self.bias.double()
        if self.tr:
            return F.conv_transpose1d(x, w, b, stride=self.ds, padding=self.pad)
        return F.conv1d(x, w, b, padding=self.pad, dilation=self.ds)


TUNE = True
KSPLIT = None  # None/0: off; int; "auto" (suggestion at this B); "auto1" (B=1 suggestion for every B)
_GGML = None


def ggml_lib():
    global _GGML
    if _GGML is None:
        import ctypes as C
        _GGML = C.CDLL(os.path.join(os.path.dirname(os.path.abspath(__file__)), "build", "libggmlconv.so"))
        _GGML.ggml_conv_setup.restype = C.c_void_p
        _GGML.ggml_conv_setup.argtypes = [C.c_int] * 7 + [C.c_void_p] * 3
        _GGML.ggml_conv_run.restype = C.c_double
        _GGML.ggml_conv_run.argtypes = [C.c_void_p, C.c_int]
        _GGML.ggml_conv_get.argtypes = [C.c_void_p, C.c_void_p]
        _GGML.ggml_conv_free.argtypes = [C.c_void_p]
    return _GGML


def time_wall(run, target_ms=25.0, reps=7, warmup=3):
    """For self-synchronising arms (ggml): run(n) returns us per call (wall clock)."""
    import statistics
    run(warmup)
    one = max(run(1), 1.0)
    n = int(min(max(target_ms * 1000.0 / one, 3), 2000))
    vals = [run(n) for _ in range(reps)]
    return statistics.median(vals), min(vals), n


def C_byref(a):
    import ctypes
    return ctypes.byref(a)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", required=True,
                    help="vck | vck_<tag> (another libvck build via VCK_LIB) | cudnn_fma | cudnn_tf32 | kt2n | ggml | "
                         "ggml_fp32 | torch_im2col (unfold + fp32 GEMM: cuBLAS / rocBLAS)")
    ap.add_argument("--shapes", default="all")
    ap.add_argument("--B", default="1")
    ap.add_argument("--round", type=int, default=0)
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--tile", type=int, default=0)
    ap.add_argument("--target-ms", type=float, default=25.0)
    ap.add_argument("--no-tune", action="store_true")
    ap.add_argument("--len-div", type=int, default=1, help="divide every input length (sanitizer sweeps)")
    ap.add_argument("--hash", action="store_true", help="record sha256 of the output bytes (cross-build byte check)")
    ap.add_argument("--ksplit", default=None, help="vck split-K: N, auto, or auto1 (B=1 suggestion for every B)")
    a = ap.parse_args()
    if a.arm == "ggml_fp32":  # audio.cpp lowering with ggml's TF32 cuBLAS math mode overridden to fp32
        assert os.environ.get("NVIDIA_TF32_OVERRIDE") == "0", "run ggml_fp32 with NVIDIA_TF32_OVERRIDE=0"
        a.arm_label, a.arm = "ggml_fp32", "ggml"
    elif a.arm.startswith("vck_"):
        a.arm_label, a.arm = a.arm, "vck"
    else:
        a.arm_label = a.arm
    assert a.arm in ("vck", "cudnn_fma", "cudnn_tf32", "kt2n", "ggml", "torch_im2col"), a.arm
    global TUNE, KSPLIT
    TUNE = not a.no_tune and not a.tile
    KSPLIT = a.ksplit
    torch.backends.cudnn.benchmark = True
    torch.backends.cudnn.allow_tf32 = a.arm == "cudnn_tf32"
    torch.backends.cuda.matmul.allow_tf32 = False
    if a.tile:
        LIB.vck_conv1d_force_tile(a.tile)
    info = vckpy.env_info()
    for spec in shapes(a.shapes):
        if a.len_div > 1:
            spec = spec[:3] + (max(spec[3] // a.len_div, 37),) + spec[4:]
        for B in [int(v) for v in a.B.split(",")]:
            case = Case(spec, B)
            if a.arm == "vck":
                fn = case.vck_fn()
            elif a.arm == "kt2n":
                fn = case.kt2n_fn()
            elif a.arm == "ggml":
                fn = case.ggml_fn()
            elif a.arm == "torch_im2col":
                fn = case.im2col_fn()
            else:
                fn = case.torch_fn()
            rec = {"shape": case.name, "family": spec[8], "B": B, "arm": a.arm_label, "round": a.round,
                   "cin": case.cin, "cout": case.cout, "lin": case.lin, "lout": case.lout, "K": case.K,
                   "ds": case.ds, "pad": case.pad, "transposed": case.tr,
                   "gflop": flops(B, case.cin, case.cout, case.lin, case.K, case.ds, case.pad, case.tr) / 1e9}
            if fn is None:
                rec["status"] = "NOT_APPLICABLE"
                print(json.dumps(rec), flush=True)
                continue
            try:
                if a.arm == "ggml":
                    med, mn, n = time_wall(fn, target_ms=a.target_ms)
                else:
                    med, mn, n = time_fn(fn, target_ms=a.target_ms)
            except Exception as e:  # noqa: BLE001
                rec["status"] = f"ERROR {e}"
                print(json.dumps(rec), flush=True)
                continue
            if a.arm == "vck":
                rec["vck_choice"] = getattr(case, "choice", None)
                rec["vck_ksplit"] = getattr(case, "ksplit", 0)
            rec.update({"status": "OK", "us_median": med, "us_min": mn, "iters": n,
                        "tflops": rec["gflop"] / (med * 1e-6) / 1e3})
            if a.hash:
                import hashlib
                o = fn.get() if a.arm == "ggml" else fn()
                torch.cuda.synchronize()
                rec["out_sha256"] = hashlib.sha256(o.detach().cpu().contiguous().numpy().tobytes()).hexdigest()
            if a.check:
                out = fn.get().clone() if a.arm == "ggml" else fn().clone()
                torch.cuda.synchronize()
                ref = case.ref64()
                err = (out.double() - ref).abs()
                rec["max_abs_err"] = err.max().item()
                rec["max_rel_err"] = (err.max() / ref.abs().max()).item()
                rec["rms_rel_err"] = (err.pow(2).mean().sqrt() / ref.pow(2).mean().sqrt()).item()
                if B > 1:
                    c1 = Case(spec, 1)
                    f1 = {"vck": c1.vck_fn, "kt2n": c1.kt2n_fn, "ggml": c1.ggml_fn, "torch_im2col": c1.im2col_fn}.get(a.arm, c1.torch_fn)()
                    torch.backends.cudnn.benchmark = True
                    for _ in range(3):
                        o1 = f1()
                    o1 = f1.get().clone() if a.arm == "ggml" else f1().clone()
                    torch.cuda.synchronize()
                    rec["batch_invariant_row0"] = bool(torch.equal(o1[0], out[0]))
                    rec["row0_maxdiff_vs_B1"] = (o1[0] - out[0]).abs().max().item()
                del ref, err
            rec["env"] = info
            print(json.dumps(rec), flush=True)
            if a.arm == "ggml":  # free ggml buffers (im2col can be ~0.8 GB)
                for cobj in (case, locals().get("c1")):
                    if cobj is not None and getattr(cobj, "gh", None):
                        ggml_lib().ggml_conv_free(cobj.gh)
                        cobj.gh = None
                c1 = None
            del case
            torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
