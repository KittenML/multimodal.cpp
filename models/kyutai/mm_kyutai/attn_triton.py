"""Single-query decode attention for the Kyutai step program (Triton, fp32 math, bf16 I/O).

One program per (row, head) reads q[D], walks the row's valid key slots in BLOCK_T tiles with an
online softmax in fp32, and writes o[D]. Used where PyTorch's fused kernels waste a 64-row Q tile
on a single query:
  * depformer self-attention: 1 query x (k+1) <= 32 keys, D = 64 (66 us/call at 64 rows with the
    mem-efficient kernel; this kernel is a few us);
  * backbone self-attention over the ring KV: 1 query x Tb keys, D = 128, key slot j valid iff
    its position off - ((off - j) mod CAP) >= 0 (the reference's RingKVCache mask with
    context = capacity).
Same precision class as the reference: bf16 inputs, fp32 scores/softmax/accumulation.
"""
import torch
import triton
import triton.language as tl


@triton.jit
def _decode_attn_kernel(Q, K, V, O, OFF,
                        sq_b, sq_h, sk_b, sk_h, sk_t, sv_b, sv_h, sv_t, so_b, so_h,
                        n_keys, cap, scale,
                        D: tl.constexpr, BLOCK_T: tl.constexpr, RING: tl.constexpr):
    b = tl.program_id(0)
    h = tl.program_id(1)
    d = tl.arange(0, D)
    q = tl.load(Q + b * sq_b + h * sq_h + d).to(tl.float32) * scale
    if RING:
        off = tl.load(OFF + b)
    m_i = tl.sum(tl.zeros([BLOCK_T], dtype=tl.float32), axis=0) - float("inf")
    l_i = tl.sum(tl.zeros([BLOCK_T], dtype=tl.float32), axis=0)
    acc = tl.zeros([D], dtype=tl.float32)
    for t0 in range(0, n_keys, BLOCK_T):
        t = t0 + tl.arange(0, BLOCK_T)
        valid = t < n_keys
        if RING:
            pos = off - ((off - t + cap) % cap)
            valid = valid & (pos >= 0)
        k = tl.load(K + b * sk_b + h * sk_h + t[:, None] * sk_t + d[None, :],
                    mask=valid[:, None], other=0.0).to(tl.float32)
        s = tl.sum(k * q[None, :], axis=1)
        s = tl.where(valid, s, -float("inf"))
        m_new = tl.maximum(m_i, tl.max(s, axis=0))
        alpha = tl.exp(m_i - m_new)
        p = tl.exp(s - m_new)
        p = tl.where(valid, p, 0.0)
        v = tl.load(V + b * sv_b + h * sv_h + t[:, None] * sv_t + d[None, :],
                    mask=valid[:, None], other=0.0).to(tl.float32)
        acc = acc * alpha + tl.sum(p[:, None] * v, axis=0)
        l_i = l_i * alpha + tl.sum(p, axis=0)
        m_i = m_new
    o = acc / l_i
    tl.store(O + b * so_b + h * so_h + d, o.to(O.dtype.element_ty))


def decode_attention(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, n_keys: int,
                     offsets: torch.Tensor | None = None, cap: int = 0) -> torch.Tensor:
    """q [B, H, 1, D]; k, v [B, H, T, D] (any strides, last dim contiguous); keys 0..n_keys-1.
    With offsets (per-row long tensor) slots are masked by ring position (see module doc)."""
    B, H, _, D = q.shape
    out = torch.empty(B, H, 1, D, device=q.device, dtype=q.dtype)
    assert q.stride(-1) == 1 and k.stride(-1) == 1 and v.stride(-1) == 1
    ring = offsets is not None
    block = 32 if n_keys <= 32 else 64
    _decode_attn_kernel[(B, H)](
        q, k, v, out, offsets if ring else q,
        q.stride(0), q.stride(1), k.stride(0), k.stride(1), k.stride(2),
        v.stride(0), v.stride(1), v.stride(2), out.stride(0), out.stride(1),
        n_keys, max(cap, 1), 1.0 / D ** 0.5,
        D=D, BLOCK_T=block, RING=ring, num_warps=4 if D >= 128 else 2)
    return out
