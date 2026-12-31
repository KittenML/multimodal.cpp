// Thin wrappers for the PTX the LTX-2.5 kernels use, and the tile layout of their Q8_0 operands.
#pragma once
#include <cuda_fp16.h>
#include <cstdint>

// The tensor core adds its int32 dot product to the accumulator we pass in. Passing the bit pattern of 1.5*2^23 makes
// the result, read as a float, exactly 1.5*2^23 + dot (|dot| <= 32*127*128 < 2^22), so no int->float conversion is
// needed.
constexpr int kMagicI = 0x4B400000;
constexpr float kMagicF = 12582912.0f;

// Shared memory serves 128 bytes per clock from 32 four-byte banks. ldmatrix reads the same 16-byte column of 8 rows;
// with 64-byte rows those would all fall into 2 of the 8 sixteen-byte bank groups. XOR the column with the row so 8
// rows use 8 different groups.
__host__ __device__ __forceinline__ int swz(int row, int c16) { return row * 64 + ((c16 ^ ((row >> 1) & 3)) << 4); }
// One GEMM stage of one operand: 128 rows (or tokens) x 64 bytes of K in swz order, and the scale of each 32-byte
// block.
struct alignas(16) XStage {
    int8_t v[128 * 64];
    float s[128][2];
};
struct alignas(16) WStage {
    int8_t v[128 * 64];
    half s[128][2];
};

__device__ __forceinline__ uint32_t sh(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
// volatile and "memory": the compiler does not see that these read shared memory, and must not move them across a
// barrier.
__device__ __forceinline__ void ldm4(uint32_t (&r)[4], uint32_t p) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
                 : "r"(p)
                 : "memory");
}
__device__ __forceinline__ void ldm4(uint32_t (&r)[4], const void* p) { ldm4(r, sh(p)); }
__device__ __forceinline__ void ldm4t(uint32_t (&r)[4], const void* p) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
                 : "r"(sh(p))
                 : "memory");
}
__device__ __forceinline__ float ex2(float x) {
    float y;
    asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
    return y;
}

#if __CUDA_ARCH__ >= 800
__device__ __forceinline__ void mma_i8(int (&d)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1,
                                       const int (&c)[4]) {
    asm("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%11,%12,%13};"
        : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1), "r"(c[0]), "r"(c[1]), "r"(c[2]), "r"(c[3]));
}
__device__ __forceinline__ void mma_f16(float (&c)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
    asm("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
// Asynchronous 16-byte copies, tracked per thread in commit groups.
template <int OFF>  // bytes added to both addresses, inside the instruction
__device__ __forceinline__ void cpa16(uint32_t s, const void* g) {
    asm volatile("cp.async.cg.shared.global [%0+%2], [%1+%2], 16;" ::"r"(s), "l"(__cvta_generic_to_global(g)), "n"(OFF)
                 : "memory");
}
__device__ __forceinline__ void cpa16(void* s, const void* g) { cpa16<0>(sh(s), g); }
__device__ __forceinline__ void cpa_commit() { asm volatile("cp.async.commit_group;" ::: "memory"); }
template <int N>
__device__ __forceinline__ void cpa_wait() {
    asm volatile("cp.async.wait_group %0;" ::"n"(N) : "memory");
}
#else  // release builds also compile for 7.5, which has none of these; ltx25_dit_open refuses such a card
__device__ void mma_i8(int (&)[4], const uint32_t (&)[4], uint32_t, uint32_t, const int (&)[4]) {}
__device__ void mma_f16(float (&)[4], const uint32_t (&)[4], uint32_t, uint32_t) {}
template <int OFF>
__device__ void cpa16(uint32_t, const void*) {}
__device__ void cpa16(void*, const void*) {}
__device__ void cpa_commit() {}
template <int N>
__device__ void cpa_wait() {}
#endif

#if __CUDA_ARCH__ >= 1200
// Hardware bulk copies and the barrier objects that track them.
__device__ __forceinline__ void mb_init(uint64_t* b, int n) {
    asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" ::"r"(sh(b)), "r"(n) : "memory");
}
__device__ __forceinline__ void mb_arrive(uint64_t* b) {
    asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" ::"r"(sh(b)) : "memory");
}
__device__ __forceinline__ void mb_expect(uint64_t* b, uint32_t bytes) {
    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" ::"r"(sh(b)), "r"(bytes) : "memory");
}
__device__ __forceinline__ void mb_wait(uint64_t* b, uint32_t parity) {
    uint32_t ok;
    do
        asm volatile("{\n.reg .pred p;\nmbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2;\nselp.b32 %0, 1, 0, p;\n}"
                     : "=r"(ok)
                     : "r"(sh(b)), "r"(parity)
                     : "memory");
    while (!ok);
}
// Bulk copies access memory through the asynchronous proxy. Without this fence the hardware may let one overwrite shared
// memory that ordinary loads issued before it have not read yet (PTX ISA, "Async Proxy"). The other direction, reading
// what a finished copy has written, needs none.
__device__ __forceinline__ void async_fence() { asm volatile("fence.proxy.async.shared::cta;" ::: "memory"); }
// The destination is .shared::cta, this block's own shared memory. With .shared::cluster the compiler adds a driver call
// for other blocks' memory, and its stack makes the driver set aside 3.55 GB on an RTX 5090 until the process ends.
__device__ __forceinline__ void bulk(void* s, const void* g, uint32_t bytes, uint64_t* b) {
    asm volatile("cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];" ::"r"(sh(s)),
                 "l"(__cvta_generic_to_global(g)), "r"(bytes), "r"(sh(b))
                 : "memory");
}
#endif
