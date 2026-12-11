"""Stage screen: one residual-block step per model family, PyTorch reference ops vs vck fused kernels.

  kokoro / mithi (AdaINResBlock1, istftnet.py): xt = AdaIN1(x,s); xt = Snake(xt,a1); xt = c1(xt) [K, d];
                                              xt = AdaIN2(xt,s); xt = Snake(xt,a2); xt = c2(xt) [K, 1]; x = xt + x
  turbo HiFT (CosyVoice ResBlock):            xt = Snake(x,a1); xt = c1(xt) [K, d]; xt = Snake(xt,a2); xt = c2(xt); x = xt + x
  sano bank branch (piper_runtime.cpp):       y1 = c1(lrelu(x, 0.1)) + x [K, d1]; y2 = c2(lrelu(y1, 0.1)) + y1 [K, d2]

torch arm: exactly those ops (F.instance_norm, elementwise, cuDNN conv; TF32 off; cudnn.benchmark=True).
vck arm:   kokoro: vck_adain_fold + vck_conv1d(pre=AFFINE_SNAKE) twice (residual in the 2nd epilogue);
           turbo:  vck_conv1d(pre=SNAKE) twice; sano: vck_conv1d(pre=LEAKY, res) twice.
"""
import argparse
import ctypes
import json
import math

import torch
import torch.nn.functional as F

import vckpy
from vckpy import ConvArgs, LIB, stream, time_fn

LIB.vck_adain_fold.argtypes = [ctypes.c_void_p, ctypes.c_longlong, ctypes.c_int, ctypes.c_int, ctypes.c_int,
                               ctypes.c_void_p, ctypes.c_void_p, ctypes.c_float, ctypes.c_void_p, ctypes.c_void_p,
                               ctypes.c_void_p]
LIB.vck_adain_fold.restype = ctypes.c_int
LIB.vck_prologue_apply.argtypes = [ctypes.c_void_p, ctypes.c_longlong, ctypes.c_void_p, ctypes.c_longlong, ctypes.c_int,
                                   ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_float, ctypes.c_void_p,
                                   ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p]
LIB.vck_prologue_apply.restype = ctypes.c_int
VCK_PRE_LEAKY, VCK_PRE_SNAKE, VCK_PRE_AFFINE_SNAKE = 1, 2, 3


def steps(sel):
    S = []
    for (C, T, st) in [(256, 5600, "s1"), (128, 33600, "s2")]:
        for K in (3, 7, 11):
            for d in (1, 3, 5):
                S.append(("kokoro", f"kokrb_{st}_k{K}_d{d}", C, T, K, d, 1))
    for (C, T, st) in [(256, 4000, "s1"), (128, 20000, "s2"), (64, 60000, "s3")]:
        for K in (3, 7, 11):
            for d in (1, 3, 5):
                S.append(("turbo", f"hiftrb_{st}_k{K}_d{d}", C, T, K, d, 1))
    for (C, T, st) in [(96, 3448, "res0"), (48, 27584, "res1"), (24, 110336, "res2")]:
        for (K, d1, d2) in [(3, 1, 2), (5, 2, 6), (7, 3, 12)]:
            S.append(("sano", f"sanorb_{st}_k{K}", C, T, K, d1, d2))
    toks = set(sel.split(","))
    return [s for s in S if sel == "all" or s[0] in toks or s[1] in toks]


class Step:
    def __init__(self, spec, B, seed=99):
        fam, name, C, T, K, d1, d2 = spec
        self.fam, self.name, self.C, self.T, self.K, self.d1, self.d2, self.B = fam, name, C, T, K, d1, d2, B
        g = torch.Generator().manual_seed(seed)
        xs = [torch.randn(C, T, generator=torch.Generator().manual_seed(seed * 1000 + b)) * 0.5 for b in range(B)]
        self.x = torch.stack(xs).cuda().contiguous()
        sd = 1.0 / math.sqrt(C * K)
        self.w1 = (torch.randn(C, C, K, generator=g) * sd).float()
        self.w2 = (torch.randn(C, C, K, generator=g) * sd).float()
        self.b1 = (torch.randn(C, generator=g) * 0.1).cuda()
        self.b2 = (torch.randn(C, generator=g) * 0.1).cuda()
        self.a1 = (torch.rand(C, generator=g) * 0.8 + 0.2).cuda()
        self.a2 = (torch.rand(C, generator=g) * 0.8 + 0.2).cuda()
        gs = [torch.randn(4, C, generator=torch.Generator().manual_seed(seed * 77 + b)) * 0.3 for b in range(B)]
        gs = torch.stack(gs).cuda()  # [B,4,C]: gamma1, beta1, gamma2, beta2 (the style fc outputs)
        self.g1, self.be1, self.g2, self.be2 = [gs[:, i, :].contiguous() for i in range(4)]
        self.w1d, self.w2d = self.w1.cuda(), self.w2.cuda()
        self.p1 = d1 * (K - 1) // 2
        self.p2 = d2 * (K - 1) // 2

    # ---- reference ops (also the fp64 oracle when called on double tensors) ----
    def torch_ops(self, x, w1, w2, b1, b2, a1, a2, g1, be1, g2, be2):
        if self.fam == "kokoro":
            xt = F.instance_norm(x, eps=1e-5)
            xt = (1 + g1.unsqueeze(-1)) * xt + be1.unsqueeze(-1)
            a = a1.view(1, -1, 1)
            xt = xt + (1 / a) * (torch.sin(a * xt) ** 2)
            xt = F.conv1d(xt, w1, b1, padding=self.p1, dilation=self.d1)
            xt = F.instance_norm(xt, eps=1e-5)
            xt = (1 + g2.unsqueeze(-1)) * xt + be2.unsqueeze(-1)
            a = a2.view(1, -1, 1)
            xt = xt + (1 / a) * (torch.sin(a * xt) ** 2)
            xt = F.conv1d(xt, w2, b2, padding=self.p2, dilation=self.d2)
            return xt + x
        if self.fam == "turbo":
            a = a1.view(1, -1, 1)
            xt = x + (1 / a) * (torch.sin(a * x) ** 2)
            xt = F.conv1d(xt, w1, b1, padding=self.p1, dilation=self.d1)
            a = a2.view(1, -1, 1)
            xt = xt + (1 / a) * (torch.sin(a * xt) ** 2)
            xt = F.conv1d(xt, w2, b2, padding=self.p2, dilation=self.d2)
            return xt + x
        y1 = F.conv1d(F.leaky_relu(x, 0.1), w1, b1, padding=self.p1, dilation=self.d1) + x
        return F.conv1d(F.leaky_relu(y1, 0.1), w2, b2, padding=self.p2, dilation=self.d2) + y1

    def torch_fn(self):
        args = (self.x, self.w1d, self.w2d, self.b1, self.b2, self.a1, self.a2, self.g1, self.be1, self.g2, self.be2)
        return lambda: self.torch_ops(*args)

    def ref64(self):
        args = [t.double() for t in (self.x, self.w1d, self.w2d, self.b1, self.b2, self.a1, self.a2, self.g1, self.be1,
                                     self.g2, self.be2)]
        return self.torch_ops(*args)

    def _conv(self, x, y, wp, bias, K, d, pad, pre, slope=0.0, alpha=None, inv=None, sc=None, sh=None, res=None):
        a = ConvArgs()
        C, T, B = self.C, self.T, self.B
        a.x = x.data_ptr(); a.x_bstride = C * T
        a.y = y.data_ptr(); a.y_bstride = C * T
        a.wp = wp.data_ptr(); a.bias = bias.data_ptr()
        a.res = res.data_ptr() if res is not None else None; a.res_bstride = C * T
        a.out_scale = 1.0
        a.B, a.cin, a.cout, a.lin, a.lout = B, C, C, T, T
        a.K, a.dil, a.pad, a.transposed, a.pre, a.slope = K, d, pad, 0, pre, slope
        a.alpha = alpha.data_ptr() if alpha is not None else None
        a.inv_alpha = inv.data_ptr() if inv is not None else None
        a.aff_scale = sc.data_ptr() if sc is not None else None
        a.aff_shift = sh.data_ptr() if sh is not None else None
        return a

    def vck_fn(self, tune=True, inloop=False):
        C, T, B = self.C, self.T, self.B
        self.wp1, self.wp2 = vckpy.pack_conv(self.w1), vckpy.pack_conv(self.w2)
        self.t1 = torch.empty_like(self.x)
        self.out = torch.empty_like(self.x)
        self.inv1, self.inv2 = (1 / self.a1).contiguous(), (1 / self.a2).contiguous()
        self.sc = torch.empty(B, C, device="cuda"); self.sh = torch.empty(B, C, device="cuda")
        st = stream()
        if not inloop and self.fam in ("kokoro", "turbo"):
            return self._vck_prepass(st, tune)
        if self.fam == "kokoro":
            c1 = self._conv(self.x, self.t1, self.wp1, self.b1, self.K, self.d1, self.p1, VCK_PRE_AFFINE_SNAKE,
                            alpha=self.a1, inv=self.inv1, sc=self.sc, sh=self.sh)
            c2 = self._conv(self.t1, self.out, self.wp2, self.b2, self.K, self.d2, self.p2, VCK_PRE_AFFINE_SNAKE,
                            alpha=self.a2, inv=self.inv2, sc=self.sc, sh=self.sh, res=self.x)
        elif self.fam == "turbo":
            c1 = self._conv(self.x, self.t1, self.wp1, self.b1, self.K, self.d1, self.p1, VCK_PRE_SNAKE,
                            alpha=self.a1, inv=self.inv1)
            c2 = self._conv(self.t1, self.out, self.wp2, self.b2, self.K, self.d2, self.p2, VCK_PRE_SNAKE,
                            alpha=self.a2, inv=self.inv2, res=self.x)
        else:
            c1 = self._conv(self.x, self.t1, self.wp1, self.b1, self.K, self.d1, self.p1, VCK_PRE_LEAKY, slope=0.1,
                            res=self.x)
            c2 = self._conv(self.t1, self.out, self.wp2, self.b2, self.K, self.d2, self.p2, VCK_PRE_LEAKY, slope=0.1,
                            res=self.t1)
        self._keep = (c1, c2)
        p1, p2 = ctypes.byref(c1), ctypes.byref(c2)
        kok = self.fam == "kokoro"

        def run():
            if kok:
                LIB.vck_adain_fold(self.x.data_ptr(), C * T, B, C, T, self.g1.data_ptr(), self.be1.data_ptr(), 1e-5,
                                   self.sc.data_ptr(), self.sh.data_ptr(), st)
            assert LIB.vck_conv1d(p1, st) == 0
            if kok:
                LIB.vck_adain_fold(self.t1.data_ptr(), C * T, B, C, T, self.g2.data_ptr(), self.be2.data_ptr(), 1e-5,
                                   self.sc.data_ptr(), self.sh.data_ptr(), st)
            assert LIB.vck_conv1d(p2, st) == 0
            return self.out
        if tune:  # tune each conv on its real inputs (needs the fold outputs in place first)
            if kok:
                LIB.vck_adain_fold(self.x.data_ptr(), C * T, B, C, T, self.g1.data_ptr(), self.be1.data_ptr(), 1e-5,
                                   self.sc.data_ptr(), self.sh.data_ptr(), st)
            LIB.vck_conv1d_tune(p1, st)
            LIB.vck_conv1d_tune(p2, st)
            torch.cuda.synchronize()
        return run


def _vck_prepass(self, st, tune):
    """sin-based prologues (AdaIN+Snake, Snake) as a separate elementwise pass, then the conv with pre=NONE."""
    C, T, B = self.C, self.T, self.B
    self.ta = torch.empty_like(self.x)
    pre = VCK_PRE_AFFINE_SNAKE if self.fam == "kokoro" else VCK_PRE_SNAKE
    c1 = self._conv(self.ta, self.t1, self.wp1, self.b1, self.K, self.d1, self.p1, 0)
    c2 = self._conv(self.ta, self.out, self.wp2, self.b2, self.K, self.d2, self.p2, 0, res=self.x)
    self._keep = (c1, c2)
    p1, p2 = ctypes.byref(c1), ctypes.byref(c2)
    kok = self.fam == "kokoro"
    sc, sh = (self.sc.data_ptr(), self.sh.data_ptr()) if kok else (None, None)

    def step(src, g, be, alpha, inv, pconv):
        if kok:
            LIB.vck_adain_fold(src.data_ptr(), C * T, B, C, T, g.data_ptr(), be.data_ptr(), 1e-5, sc, sh, st)
        assert LIB.vck_prologue_apply(src.data_ptr(), C * T, self.ta.data_ptr(), C * T, B, C, T, pre, 0.0,
                                      alpha.data_ptr(), inv.data_ptr(), sc, sh, st) == 0
        assert LIB.vck_conv1d(pconv, st) == 0

    def run():
        step(self.x, self.g1, self.be1, self.a1, self.inv1, p1)
        step(self.t1, self.g2, self.be2, self.a2, self.inv2, p2)
        return self.out
    if tune:
        LIB.vck_conv1d_tune(p1, st)
        LIB.vck_conv1d_tune(p2, st)
        torch.cuda.synchronize()
    return run


Step._vck_prepass = _vck_prepass


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", required=True, choices=["vck", "vck_inloop", "torch"])
    ap.add_argument("--steps", default="all")
    ap.add_argument("--B", default="1,4")
    ap.add_argument("--round", type=int, default=0)
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--target-ms", type=float, default=15.0)
    a = ap.parse_args()
    torch.backends.cudnn.benchmark = True
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    info = vckpy.env_info()
    for spec in steps(a.steps):
        for B in [int(v) for v in a.B.split(",")]:
            s = Step(spec, B)
            fn = s.torch_fn() if a.arm == "torch" else s.vck_fn(inloop=a.arm == "vck_inloop")
            rec = {"shape": s.name, "family": s.fam, "B": B, "arm": a.arm, "round": a.round, "C": s.C, "T": s.T, "K": s.K,
                   "d1": s.d1, "d2": s.d2, "gflop": 2 * 2.0 * B * s.C * s.C * s.K * s.T / 1e9}
            med, mn, n = time_fn(fn, target_ms=a.target_ms)
            rec.update({"status": "OK", "us_median": med, "us_min": mn, "iters": n, "tflops": rec["gflop"] / (med * 1e-6) / 1e3})
            if a.check:
                out = fn().clone(); torch.cuda.synchronize()
                ref = s.ref64()
                err = (out.double() - ref).abs()
                rec["max_rel_err"] = (err.max() / ref.abs().max()).item()
                rec["rms_rel_err"] = (err.pow(2).mean().sqrt() / ref.pow(2).mean().sqrt()).item()
                if B > 1:
                    s1 = Step(spec, 1)
                    f1 = s1.torch_fn() if a.arm == "torch" else s1.vck_fn(inloop=a.arm == "vck_inloop")
                    o1 = f1().clone(); torch.cuda.synchronize()
                    rec["batch_invariant_row0"] = bool(torch.equal(o1[0], out[0]))
                    rec["row0_maxdiff_vs_B1"] = (o1[0] - out[0]).abs().max().item()
                    del s1
                del ref, err
            rec["env"] = info
            print(json.dumps(rec), flush=True)
            del s
            torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
