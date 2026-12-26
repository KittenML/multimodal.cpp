// Run-time x86 instruction-set level (see backend/cpu/x86_isa.hpp).
#include "../x86_isa.hpp"
#include <cstdlib>
#include <cstring>

bool kt_x86_avx512_vnni_hw()
{
#if defined(KT_X86_ISA_DISPATCH_BUILD) && defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
    static const bool ok = [] {
        __builtin_cpu_init();
        return __builtin_cpu_supports("avx512f") && __builtin_cpu_supports("avx512bw") &&
               __builtin_cpu_supports("avx512vl") && __builtin_cpu_supports("avx512dq") &&
               __builtin_cpu_supports("avx512vnni");
    }();
    return ok;
#else
    return false;
#endif
}

int kt_x86_level()
{
    static const int level = [] {
        const char* e = std::getenv("KITTEN_X86_ISA");
        if (e && !std::strcmp(e, "avx2")) return KT_X86_AVX2;
        return kt_x86_avx512_vnni_hw() ? KT_X86_AVX512_VNNI : KT_X86_AVX2;
    }();
    return level;
}

const char* kt_x86_isa_name(int isa) { return isa == KT_X86_AVX512_VNNI ? "avx512-vnni" : "avx2"; }
