"""ctypes binding for libvck.so + shared timing helpers (bench host only)."""
import ctypes as C
import os
import statistics

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
LIB = C.CDLL(os.environ.get("VCK_LIB", os.path.join(HERE, "build", "libvck.so")))
REF = None
_ref_path = os.path.join(HERE, "build", "libkt2nref.so")
if os.path.exists(_ref_path):
    REF = C.CDLL(_ref_path)


class ConvArgs(C.Structure):
    _fields_ = [
        ("x", C.c_void_p), ("x_bstride", C.c_longlong),
        ("y", C.c_void_p), ("y_bstride", C.c_longlong),
        ("wp", C.c_void_p), ("bias", C.c_void_p), ("res", C.c_void_p), ("res_bstride", C.c_longlong),
        ("out_scale", C.c_float),
        ("B", C.c_int), ("cin", C.c_int), ("cout", C.c_int), ("lin", C.c_int), ("lout", C.c_int),
        ("K", C.c_int), ("dil", C.c_int), ("pad", C.c_int), ("transposed", C.c_int),
        ("pre", C.c_int), ("slope", C.c_float),
        ("alpha", C.c_void_p), ("inv_alpha", C.c_void_p), ("aff_scale", C.c_void_p), ("aff_shift", C.c_void_p),
        ("y_cstride", C.c_longlong), ("y_tstride", C.c_longlong),
        ("ksplit", C.c_int), ("ws", C.c_void_p),  # split-K
    ]


LIB.vck_conv1d.argtypes = [C.POINTER(ConvArgs), C.c_void_p]
LIB.vck_conv1d.restype = C.c_int
LIB.vck_conv1d_packed_floats.restype = C.c_size_t
LIB.vck_conv1d_packed_floats.argtypes = [C.c_int, C.c_int, C.c_int]
LIB.vck_convt1d_packed_floats.restype = C.c_size_t
LIB.vck_convt1d_packed_floats.argtypes = [C.c_int, C.c_int, C.c_int, C.c_int]
LIB.vck_conv1d_pack.argtypes = [C.c_void_p, C.c_int, C.c_int, C.c_int, C.c_void_p]
LIB.vck_convt1d_pack.argtypes = [C.c_void_p, C.c_int, C.c_int, C.c_int, C.c_int, C.c_void_p]
LIB.vck_conv1d_force_tile.argtypes = [C.c_int]
LIB.vck_lstm_workspace_bytes.restype = C.c_size_t
LIB.vck_lstm_workspace_bytes.argtypes = [C.c_int, C.c_int, C.c_int]
LIB.vck_lstm_persistent.argtypes = [C.c_void_p, C.c_void_p, C.c_void_p, C.c_int, C.c_int, C.c_int, C.c_int,
                                    C.c_void_p, C.c_void_p, C.c_void_p]
LIB.vck_lstm_unrolled.argtypes = LIB.vck_lstm_persistent.argtypes
LIB.vck_lstm_force_upb.argtypes = [C.c_int]
if REF is not None:
    REF.kt2n_conv1d_big.argtypes = [C.c_void_p, C.c_int, C.c_int, C.c_int, C.c_void_p, C.c_int, C.c_int, C.c_void_p,
                                   C.c_void_p, C.c_int, C.c_int, C.c_int, C.c_int, C.c_void_p, C.c_void_p,
                                   C.c_void_p, C.c_void_p]


def ptr(t):
    return None if t is None else C.c_void_p(t.data_ptr())


def stream():
    return C.c_void_p(torch.cuda.current_stream().cuda_stream)


def pack_conv(w):
    """w: torch [cout][cin][K] float32 (cpu) -> packed device tensor."""
    cout, cin, K = w.shape
    n = LIB.vck_conv1d_packed_floats(cin, cout, K)
    out = torch.empty(n, dtype=torch.float32)
    wc = w.contiguous().float().cpu()
    LIB.vck_conv1d_pack(C.c_void_p(wc.data_ptr()), cin, cout, K, C.c_void_p(out.data_ptr()))
    return out.cuda()


def pack_convt(w, stride):
    """w: torch [cin][cout][K] (ConvTranspose1d layout) -> packed device tensor."""
    cin, cout, K = w.shape
    n = LIB.vck_convt1d_packed_floats(cin, cout, K, stride)
    out = torch.empty(n, dtype=torch.float32)
    wc = w.contiguous().float().cpu()
    LIB.vck_convt1d_pack(C.c_void_p(wc.data_ptr()), cin, cout, K, stride, C.c_void_p(out.data_ptr()))
    return out.cuda()


def time_fn(fn, target_ms=25.0, reps=7, warmup=3):
    """CUDA-event timing: warm up, calibrate n so one rep >= target_ms, return (median_us, min_us, n)."""
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    s.record(); fn(); e.record(); torch.cuda.synchronize()
    one = max(s.elapsed_time(e), 1e-3)
    n = int(min(max(target_ms / one, 3), 2000))
    vals = []
    for _ in range(reps):
        s.record()
        for _ in range(n):
            fn()
        e.record()
        torch.cuda.synchronize()
        vals.append(s.elapsed_time(e) * 1000.0 / n)
    return statistics.median(vals), min(vals), n


def env_info():
    p = torch.cuda.get_device_properties(0)
    return {
        "gpu": p.name, "sms": p.multi_processor_count, "torch": torch.__version__,
        "cuda": torch.version.cuda, "cudnn": torch.backends.cudnn.version(),
    }

LIB.vck_conv1d_debug.argtypes = [C.c_int]
if os.environ.get("VCK_DEBUG"):
    LIB.vck_conv1d_debug(int(os.environ["VCK_DEBUG"]))
LIB.vck_conv1d_kernel_version.argtypes = [C.c_int]
if os.environ.get("VCK_KVER"):
    LIB.vck_conv1d_kernel_version(int(os.environ["VCK_KVER"]))
LIB.vck_conv1d_phase_order.argtypes = [C.c_int]
if os.environ.get("VCK_PHASE_FAST"):
    LIB.vck_conv1d_phase_order(int(os.environ["VCK_PHASE_FAST"]))
LIB.vck_conv1d_tune.argtypes = [C.POINTER(ConvArgs), C.c_void_p]
LIB.vck_conv1d_tune.restype = C.c_int
# Apply optional tuning controls when the linked library exposes them.
for _sym, _env in (("vck_conv1d_small_win", "VCK_SMALL_WIN"), ("vck_conv1d_tile_limit", "VCK_TILE_LIMIT")):
    if hasattr(LIB, _sym):
        getattr(LIB, _sym).argtypes = [C.c_int]
        if os.environ.get(_env):
            getattr(LIB, _sym)(int(os.environ[_env]))

for _sym in ("vck_conv1d_ws_floats", "vck_conv1d_suggest_ksplit"):
    if hasattr(LIB, _sym):
        getattr(LIB, _sym).argtypes = [C.POINTER(ConvArgs)]
if hasattr(LIB, "vck_conv1d_ws_floats"):
    LIB.vck_conv1d_ws_floats.restype = C.c_size_t
    LIB.vck_conv1d_suggest_ksplit.restype = C.c_int
