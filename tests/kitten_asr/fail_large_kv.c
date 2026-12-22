#define _GNU_SOURCE
#include <dlfcn.h>
#include <errno.h>
#include <stdlib.h>

/* The Tiny int4 decoder's 2048-position KV allocation, while the test is armed. */
int posix_memalign(void **ptr, size_t alignment, size_t size) {
    static int (*allocate)(void **, size_t, size_t);
    if (!allocate) allocate = dlsym(RTLD_NEXT, "posix_memalign");
    if (getenv("KASR_TEST_FAIL_ALL_KV") && (size == 117440512 || size == 234881024)) return ENOMEM;
    if (getenv("KASR_TEST_FAIL_LARGE_KV") && size == 234881024) return ENOMEM;
    return allocate(ptr, alignment, size);
}
