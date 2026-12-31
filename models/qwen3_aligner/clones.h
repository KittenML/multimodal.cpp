// One build of a function per instruction set, picked when the program starts. Not under a sanitizer: GCC runs the
// picker before ThreadSanitizer is ready, and AddressSanitizer leaves the AVX-512 build's stack misaligned.
#pragma once

#if defined(__x86_64__) && defined(__linux__) && defined(__GNUC__) && !defined(__clang__) && \
    !defined(__SANITIZE_ADDRESS__) && !defined(__SANITIZE_THREAD__)
#define MM_CLONES __attribute__((target_clones("avx512f", "arch=haswell", "default")))
#else
#define MM_CLONES
#endif
