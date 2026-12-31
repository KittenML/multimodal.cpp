// One build of a function per instruction set, picked when the program starts.
#pragma once

#if defined(__x86_64__) && defined(__linux__) && defined(__GNUC__) && !defined(__clang__)
#define MM_CLONES __attribute__((target_clones("avx512f", "arch=haswell", "default")))
#else
#define MM_CLONES
#endif
