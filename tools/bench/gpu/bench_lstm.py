"""X2 screen: persistent LSTM (vck) vs unrolled per-step launches (vck_lstm_unrolled) vs cuDNN (torch.nn.LSTM).

Kokoro shapes: bidirectional, hidden 256, input 640 (predictor/duration/shared LSTMs) or 512 (text encoder).
Every arm times the full layer: input projection + recurrence. cuDNN gets its preferred layout
(batch_first [B,T,In]); vck uses channel-major [B,In,T] in and [B,2H,T] out (the conv layout the
models use around the LSTM), with the input projection done by vck_conv1d(K=1).
"""
import argparse
import ctypes
import json

import torch

import vckpy
from vckpy import ConvArgs, LIB, time_fn, stream


class LstmCase:
    def __init__(self, B, T, In, H=256, seed=7, lens=None):
        self.B, self.T, self.In, self.H = B, T, In, H
        g = torch.Generator().manual_seed(seed)
        self.lstm = torch.nn.LSTM(In, H, batch_first=True, bidirectional=True).cuda()
        with torch.no_grad():
            for p in self.lstm.parameters():
                p.copy_(torch.randn(p.shape, generator=g) * (1.0 / H ** 0.5))
        xs = []
        for b in range(B):
            gb = torch.Generator().manual_seed(seed * 1000 + b)
            xs.append(torch.randn(T, In, generator=gb))
        self.x_btc = torch.stack(xs).cuda().contiguous()          # [B,T,In]
        self.x_bct = self.x_btc.transpose(1, 2).contiguous()      # [B,In,T]
        self.lens_list = lens or [T] * B
        self.lens = torch.tensor(self.lens_list, dtype=torch.int32, device="cuda")
        L = self.lstm
        w_ih = torch.cat([L.weight_ih_l0, L.weight_ih_l0_reverse], 0).detach()        # [8H, In]
        self.b_cat = torch.cat([L.bias_ih_l0 + L.bias_hh_l0, L.bias_ih_l0_reverse + L.bias_hh_l0_reverse], 0).detach().contiguous()
        self.whh = torch.stack([L.weight_hh_l0, L.weight_hh_l0_reverse], 0).detach().contiguous()  # [2,4H,H]
        self.wp = vckpy.pack_conv(w_ih.unsqueeze(-1).cpu())
        self.gin = torch.empty(B, T, 8 * H, device="cuda")  # time-major (see vck.h)
        self.out = torch.empty(B, 2 * H, T, device="cuda")
        self.ws = torch.zeros(LIB.vck_lstm_workspace_bytes(B, H, 2) // 4 + 64, device="cuda")
        a = ConvArgs()
        a.x = self.x_bct.data_ptr(); a.x_bstride = In * T
        a.y = self.gin.data_ptr(); a.y_bstride = 8 * H * T
        a.wp = self.wp.data_ptr(); a.bias = self.b_cat.data_ptr(); a.res = None; a.res_bstride = 0; a.out_scale = 1.0
        a.B, a.cin, a.cout, a.lin, a.lout = B, In, 8 * H, T, T
        a.K, a.dil, a.pad, a.transposed, a.pre, a.slope = 1, 1, 0, 0, 0, 0.0
        a.y_cstride, a.y_tstride = 1, 8 * H
        self.proj_args = a

    def proj(self):
        rc = LIB.vck_conv1d(ctypes.byref(self.proj_args), stream())
        assert rc == 0, rc

    def vck_persist(self):
        st = stream()

        def run():
            self.proj()
            rc = LIB.vck_lstm_persistent(self.gin.data_ptr(), self.whh.data_ptr(), self.lens.data_ptr(), self.B, self.T,
                                         self.H, 2, self.out.data_ptr(), self.ws.data_ptr(), st)
            assert rc == 0, rc
            return self.out
        return run

    def vck_unrolled(self):
        st = stream()

        def run():
            self.proj()
            rc = LIB.vck_lstm_unrolled(self.gin.data_ptr(), self.whh.data_ptr(), self.lens.data_ptr(), self.B, self.T,
                                       self.H, 2, self.out.data_ptr(), self.ws.data_ptr(), st)
            assert rc == 0, rc
            return self.out
        return run

    def cudnn(self):
        def run():
            with torch.no_grad():
                y, _ = self.lstm(self.x_btc)
            return y.transpose(1, 2)  # view only, for checks
        return run

    def ref64(self):
        L64 = torch.nn.LSTM(self.In, self.H, batch_first=True, bidirectional=True).cuda().double()
        L64.load_state_dict({k: v.double() for k, v in self.lstm.state_dict().items()})
        with torch.no_grad():
            y, _ = L64(self.x_btc.double())
        return y.transpose(1, 2)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", required=True, choices=["vck_persist", "vck_unrolled", "cudnn", "torch_native"],
                    help="cudnn = torch.nn.LSTM on cuDNN / MIOpen; torch_native = the same module with the vendor RNN "
                         "library disabled (PyTorch's own per-step GEMM + fused cell kernels)")
    ap.add_argument("--B", default="1,4,16")
    ap.add_argument("--T", default="280")
    ap.add_argument("--In", default="640")
    ap.add_argument("--round", type=int, default=0)
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--upb", type=int, default=0)
    ap.add_argument("--stress", type=int, default=0,
                    help="re-run N times and count outputs whose bytes differ from the first run (cross-block "
                         "h-exchange coherence check; a stale h read shows up as a byte difference)")
    ap.add_argument("--varlen", action="store_true", help="row b has length T - (37*b) % (T//2) (pack_padded semantics)")
    a = ap.parse_args()
    if a.arm == "torch_native":
        torch.backends.cudnn.enabled = False
        a.arm_run = "cudnn"
    else:
        a.arm_run = a.arm
    torch.backends.cudnn.benchmark = True
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    if a.upb:
        LIB.vck_lstm_force_upb(a.upb)
    info = vckpy.env_info()
    for In in [int(v) for v in a.In.split(",")]:
        for T in [int(v) for v in a.T.split(",")]:
            for B in [int(v) for v in a.B.split(",")]:
                lens = [T - (37 * b) % (T // 2) for b in range(B)] if a.varlen else None
                c = LstmCase(B, T, In, lens=lens)
                fn = getattr(c, a.arm_run)()
                rec = {"shape": f"lstm_bi_h256_in{In}_t{T}", "B": B, "T": T, "In": In, "arm": a.arm, "round": a.round}
                try:
                    med, mn, n = time_fn(fn, target_ms=25.0)
                except Exception as e:  # noqa: BLE001
                    rec["status"] = f"ERROR {e}"
                    print(json.dumps(rec), flush=True)
                    continue
                rec.update({"status": "OK", "us_median": med, "us_min": mn, "iters": n, "us_per_step": med / T})
                if a.varlen:
                    rec["lens"] = lens
                if a.stress:
                    first = fn().clone(); torch.cuda.synchronize()
                    bad = 0
                    for _ in range(a.stress):
                        o = fn()
                        if not torch.equal(o, first):
                            bad += 1
                    torch.cuda.synchronize()
                    rec["stress_runs"] = a.stress
                    rec["stress_mismatches"] = bad
                    if a.varlen and B > 1:  # every row vs the same row run alone at B=1 (batch invariance, varlen)
                        rows_ok = 0
                        for b in range(B):
                            gb = LstmCase(1, T, In, lens=[lens[b]])
                            gb.x_btc.copy_(c.x_btc[b:b + 1]); gb.x_bct.copy_(c.x_bct[b:b + 1])
                            o1 = getattr(gb, a.arm_run)()().clone(); torch.cuda.synchronize()
                            rows_ok += int(torch.equal(o1[0], first[b]))
                        rec["varlen_rows_equal_B1"] = f"{rows_ok}/{B}"
                if a.check:
                    out = fn().clone(); torch.cuda.synchronize()
                    ref = c.ref64()
                    err = (out.double() - ref).abs()
                    rec["max_abs_err"] = err.max().item()
                    rec["rms_err"] = err.pow(2).mean().sqrt().item()
                    if B > 1:
                        c1 = LstmCase(1, T, In)
                        f1 = getattr(c1, a.arm_run)()
                        for _ in range(2):
                            f1()
                        o1 = f1().clone(); torch.cuda.synchronize()
                        rec["batch_invariant_row0"] = bool(torch.equal(o1[0], out[0]))
                        rec["row0_maxdiff_vs_B1"] = (o1[0] - out[0]).abs().max().item()
                rec["env"] = info
                print(json.dumps(rec), flush=True)
                del c
                torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
