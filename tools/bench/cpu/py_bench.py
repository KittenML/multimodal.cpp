"""ONNX Runtime (MLAS) and PyTorch (oneDNN) comparator arms for the Multimodal.cpp CPU kernel bench.

Same argument syntax, input hash and JSON line as mm_bench.cpp. One fresh process = one arm x shape.
  python py_bench.py arm=ort   op=conv1d ci=256 co=256 k=11 d=5 t=5600 threads=5
  python py_bench.py arm=ort2d op=conv1d ...   (the conv expressed as a 1xK Conv2d: enables ORT's NCHWc path)
  python py_bench.py arm=torch op=gemm m=115 n=2048 k=768 threads=5
Timing: warmup >= warmup_s, then >= min_s and >= min_iter timed calls; median reported.
ORT uses IOBinding with a preallocated output (no per-call allocation); torch uses inference_mode.
"""
import json
import sys
import time

import numpy as np


def hval(n, seed):
    i = np.arange(n, dtype=np.uint64)
    v = (i * np.uint64(2654435761) + np.uint64(seed * 40503)) & np.uint64(0xFFFFFFFF)
    h = ((v ^ (v >> np.uint64(15))) * np.uint64(2246822519)) & np.uint64(0xFFFFFFFF)
    return (((h ^ (h >> np.uint64(13))) >> np.uint64(8)).astype(np.float32) * np.float32(1.0 / 16777216.0) - np.float32(0.5)).astype(np.float32)


def parse(argv):
    a = {}
    for s in argv:
        if "=" in s:
            k, v = s.split("=", 1)
            a[k] = v
    return a


def time_it(run, warm_s, min_s, min_iter):
    t0 = time.perf_counter()
    n = 0
    while n < 2 or time.perf_counter() - t0 < warm_s:
        run()
        n += 1
    ms = []
    t0 = time.perf_counter()
    while len(ms) < min_iter or time.perf_counter() - t0 < min_s:
        s = time.perf_counter()
        run()
        ms.append((time.perf_counter() - s) * 1e3)
    ms.sort()
    return ms


def main():
    a = parse(sys.argv[1:])
    arm = a.get("arm", "ort")
    op = a.get("op", "conv1d")
    threads = int(a.get("threads", "1"))
    warm_s, min_s, min_iter = float(a.get("warmup_s", 0.5)), float(a.get("min_s", 2.0)), int(a.get("min_iter", 10))
    if op == "conv1d":
        ci, co, k, d, t = (int(a.get(x, dv)) for x, dv in (("ci", 256), ("co", 256), ("k", 3), ("d", 1), ("t", 5600)))
        pad = d * (k - 1) // 2
        x = hval(ci * t, 1).reshape(1, ci, t)
        w = hval(co * ci * k, 2).reshape(co, ci, k)
        b = hval(co, 3)
        T = t + 2 * pad - d * (k - 1)
        flop = 2.0 * ci * co * k * T
        shape = f"ci{ci}_co{co}_k{k}_d{d}_t{t}"
        out_shape = (1, co, T)
    elif op == "bilstm":
        T, K, H = (int(a.get(x, dv)) for x, dv in (("t", 280), ("in", 640), ("h", 256)))
        x = hval(T * K, 1).reshape(T, K)
        wall = hval(4 * H * (K + H) * 2, 2)
        ball = hval(16 * H, 3)
        per = 4 * H * (K + H)
        wih = [wall[d * per: d * per + 4 * H * K].reshape(4 * H, K) for d in (0, 1)]
        whh = [wall[d * per + 4 * H * K: (d + 1) * per].reshape(4 * H, H) for d in (0, 1)]
        bih = [ball[8 * H * d: 8 * H * d + 4 * H] for d in (0, 1)]
        bhh = [ball[8 * H * d + 4 * H: 8 * H * (d + 1)] for d in (0, 1)]
        flop = 2.0 * T * (4.0 * H * K + 4.0 * H * H) * 2
        shape = f"t{T}_in{K}_h{H}"
        out_shape = (T, 2, 1, H)
    else:
        m, n, kk = (int(a.get(x, dv)) for x, dv in (("m", 115), ("n", 768), ("k", 768)))
        x = hval(m * kk, 1).reshape(m, kk)
        w = hval(n * kk, 2).reshape(n, kk)
        b = hval(n, 3)
        flop = 2.0 * m * n * kk
        shape = f"m{m}_n{n}_k{kk}"
        out_shape = (m, n)

    info = {}
    if arm == "ov":
        # OpenVINO CPU plugin on the same single-op ONNX graph (FP32 inference precision forced: the CPU plugin would
        # otherwise run bf16 on CPUs that have it); latency hint, `threads` inference threads, pinning on.
        import openvino as ov
        from onnx import TensorProto, helper, numpy_helper
        if op == "conv1d":
            node = helper.make_node("Conv", ["X", "W", "B"], ["Y"], kernel_shape=[k], dilations=[d], pads=[pad, pad], strides=[1])
            inits = [numpy_helper.from_array(w, "W"), numpy_helper.from_array(b, "B")]
            xi = helper.make_tensor_value_info("X", TensorProto.FLOAT, [1, ci, t])
            yo = helper.make_tensor_value_info("Y", TensorProto.FLOAT, [1, co, T])
        elif op == "gemm":
            node = helper.make_node("Gemm", ["X", "W", "B"], ["Y"], transB=1)
            inits = [numpy_helper.from_array(w, "W"), numpy_helper.from_array(b, "B")]
            xi = helper.make_tensor_value_info("X", TensorProto.FLOAT, [m, kk])
            yo = helper.make_tensor_value_info("Y", TensorProto.FLOAT, [m, n])
        else:
            raise SystemExit("ov arm: conv1d/gemm only")
        g = helper.make_graph([node], "g", [xi], [yo], inits)
        model = helper.make_model(g, opset_imports=[helper.make_opsetid("", 17)])
        model.ir_version = 8
        core = ov.Core()
        cfg = {"INFERENCE_NUM_THREADS": threads, "PERFORMANCE_HINT": "LATENCY", "INFERENCE_PRECISION_HINT": "f32",
               "NUM_STREAMS": 1, "ENABLE_CPU_PINNING": True}
        import os
        import tempfile
        fd, path = tempfile.mkstemp(suffix=".onnx", dir=os.environ.get("MM_OV_TMP", "."))
        os.close(fd)
        with open(path, "wb") as fh:
            fh.write(model.SerializeToString())
        cm = core.compile_model(core.read_model(path), "CPU", cfg)
        os.remove(path)
        req = cm.create_infer_request()
        xin = np.ascontiguousarray(x)
        req.set_input_tensor(ov.Tensor(xin))
        run = lambda: req.infer()
        info["ov_version"] = ov.get_version()
        get_out = lambda: req.get_output_tensor().data
    elif arm in ("ort", "ort2d"):
        import onnx
        import onnxruntime as ort
        from onnx import TensorProto, helper, numpy_helper

        if op == "bilstm":
            reo = lambda m: np.concatenate([m[0:H], m[3 * H:4 * H], m[H:2 * H], m[2 * H:3 * H]], axis=0)  # ifgo -> iofc
            Wn = np.stack([reo(wih[0]), reo(wih[1])]).astype(np.float32)
            Rn = np.stack([reo(whh[0]), reo(whh[1])]).astype(np.float32)
            Bn = np.stack([np.concatenate([reo(bih[d]), reo(bhh[d])]) for d in (0, 1)]).astype(np.float32)
            xin = x.reshape(T, 1, K)
            node = helper.make_node("LSTM", ["X", "W", "R", "B"], ["Y"], hidden_size=H, direction="bidirectional")
            inits = [numpy_helper.from_array(Wn, "W"), numpy_helper.from_array(Rn, "R"), numpy_helper.from_array(Bn, "B")]
            xi = helper.make_tensor_value_info("X", TensorProto.FLOAT, [T, 1, K])
            yo = helper.make_tensor_value_info("Y", TensorProto.FLOAT, [T, 2, 1, H])
        elif op == "conv1d":
            if arm == "ort2d":
                xin = x.reshape(1, ci, 1, t)
                node = helper.make_node("Conv", ["X", "W", "B"], ["Y"], kernel_shape=[1, k], dilations=[1, d], pads=[0, pad, 0, pad], strides=[1, 1])
                inits = [numpy_helper.from_array(w.reshape(co, ci, 1, k), "W"), numpy_helper.from_array(b, "B")]
                xi = helper.make_tensor_value_info("X", TensorProto.FLOAT, [1, ci, 1, t])
                yo = helper.make_tensor_value_info("Y", TensorProto.FLOAT, [1, co, 1, T])
                out_shape = (1, co, 1, T)
            else:
                xin = x
                node = helper.make_node("Conv", ["X", "W", "B"], ["Y"], kernel_shape=[k], dilations=[d], pads=[pad, pad], strides=[1])
                inits = [numpy_helper.from_array(w, "W"), numpy_helper.from_array(b, "B")]
                xi = helper.make_tensor_value_info("X", TensorProto.FLOAT, [1, ci, t])
                yo = helper.make_tensor_value_info("Y", TensorProto.FLOAT, [1, co, T])
        else:
            xin = x
            node = helper.make_node("Gemm", ["X", "W", "B"], ["Y"], transB=1)
            inits = [numpy_helper.from_array(w, "W"), numpy_helper.from_array(b, "B")]
            xi = helper.make_tensor_value_info("X", TensorProto.FLOAT, [m, kk])
            yo = helper.make_tensor_value_info("Y", TensorProto.FLOAT, [m, n])
        g = helper.make_graph([node], "g", [xi], [yo], inits)
        model = helper.make_model(g, opset_imports=[helper.make_opsetid("", 17)])
        model.ir_version = 8
        so = ort.SessionOptions()
        so.intra_op_num_threads = threads
        so.inter_op_num_threads = 1
        so.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        if a.get("ort_affinity"):  # e.g. "2;3;4;5" for the extra intra-op threads (thread 0 = caller)
            so.add_session_config_entry("session.intra_op_thread_affinities", a["ort_affinity"])
        sess = ort.InferenceSession(model.SerializeToString(), so, providers=["CPUExecutionProvider"])
        if a.get("ort_affinity") and a.get("main_cpu"):  # pin the caller (intra-op thread 0) after the pool exists
            import os
            os.sched_setaffinity(0, {int(a["main_cpu"])})
            info["main_cpu"] = int(a["main_cpu"])
        info["ort_affinity"] = a.get("ort_affinity", "")
        xin = np.ascontiguousarray(xin)
        yv = ort.OrtValue.ortvalue_from_shape_and_type(list(out_shape), np.float32, "cpu", 0)
        io = sess.io_binding()
        io.bind_cpu_input("X", xin)
        io.bind_ortvalue_output("Y", yv)
        run = lambda: sess.run_with_iobinding(io)
        info["ort_version"] = ort.__version__
        get_out = lambda: yv.numpy()
    elif arm == "torch":
        import torch
        import torch.nn.functional as F

        torch.set_num_threads(threads)
        try:
            torch.set_num_interop_threads(1)
        except RuntimeError:
            pass
        if op != "bilstm":
            xt, wt, bt = torch.from_numpy(x), torch.from_numpy(w), torch.from_numpy(b)
        res = {}
        if op == "bilstm":
            lstm = torch.nn.LSTM(K, H, bidirectional=True)
            with torch.no_grad():
                for d, sfx in ((0, ""), (1, "_reverse")):
                    getattr(lstm, "weight_ih_l0" + sfx).copy_(torch.from_numpy(wih[d]))
                    getattr(lstm, "weight_hh_l0" + sfx).copy_(torch.from_numpy(whh[d]))
                    getattr(lstm, "bias_ih_l0" + sfx).copy_(torch.from_numpy(bih[d]))
                    getattr(lstm, "bias_hh_l0" + sfx).copy_(torch.from_numpy(bhh[d]))
            lstm.eval()
            xl = torch.from_numpy(x.reshape(T, 1, K))
            def run():
                with torch.inference_mode():
                    res["y"] = lstm(xl)[0]
        elif op == "conv1d":
            def run():
                with torch.inference_mode():
                    res["y"] = F.conv1d(xt, wt, bt, padding=pad, dilation=d)
        else:
            def run():
                with torch.inference_mode():
                    res["y"] = F.linear(xt, wt, bt)
        info["torch_version"] = torch.__version__
        info["mkldnn"] = bool(torch.backends.mkldnn.is_available())
        get_out = lambda: res["y"].numpy()
    else:
        raise SystemExit("unknown arm")

    ms = time_it(run, warm_s, min_s, min_iter)
    med = ms[len(ms) // 2]
    y = np.asarray(get_out(), dtype=np.float32)
    if op == "bilstm" and arm.startswith("ort"):
        y = y.reshape(y.shape[0], 2, -1).reshape(y.shape[0], -1)
    if a.get("dump"):
        y.reshape(-1).tofile(a["dump"])
    rec = {"arm": arm, "op": op, "shape": shape, "threads": threads, "median_ms": med, "min_ms": ms[0],
           "p90_ms": ms[len(ms) * 9 // 10], "n_iter": len(ms), "gflops": flop / (med * 1e6),
           "checksum": float(y.astype(np.float64).sum())}
    rec.update(info)
    print(json.dumps(rec))


if __name__ == "__main__":
    main()
