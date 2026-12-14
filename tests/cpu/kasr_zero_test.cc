// kasr_zero_by_discard must never report success while old data can still be read; kasr_drop_consumed must never
// change what a file mapping reads.
#include <fcntl.h>
#include <sys/mman.h>
#include <unistd.h>

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#include "kasr-zero.h"

#define CHECK(x) do { if (!(x)) { fprintf(stderr, "FAIL line %d: %s\n", __LINE__, #x); exit(1); } } while (0)

static bool all(const uint8_t * p, size_t n, uint8_t v) {
    return std::all_of(p, p + n, [v](uint8_t b) { return b == v; });
}

// The caller's contract: full clear when the helper declines.
static void clear(uint8_t * p, size_t n) {
    if (!kasr_zero_by_discard(p, n)) {
        memset(p, 0, n);
    }
}

static uint8_t * map(size_t n, int flags, int fd) {
    void * p = mmap(nullptr, n, PROT_READ | PROT_WRITE, flags, fd, 0);
    CHECK(p != MAP_FAILED);
    return static_cast<uint8_t *>(p);
}

// Whether this process has the page mapped in (mincore would report the page cache for file pages).
static bool present(const uint8_t * p) {
    const int fd = open("/proc/self/pagemap", O_RDONLY);
    uint64_t entry = 0;
    CHECK(fd >= 0 && pread(fd, &entry, 8, off_t(uintptr_t(p) / sysconf(_SC_PAGESIZE) * 8)) == 8);
    close(fd);
    return entry >> 63;
}

// The loader's use: weights are consumed from an unaligned range of a read-only file mapping, then dropped.
static void drop_consumed(size_t page) {
    const size_t total = 16 * page, off = 100, len = 12 * page;
    std::vector<uint8_t> want(total);
    for (size_t i = 0; i < total; ++i) {
        want[i] = uint8_t(i * 31 + i / page);
    }
    FILE * f = tmpfile();
    CHECK(f && fwrite(want.data(), 1, total, f) == total && fflush(f) == 0);
    void * m = mmap(nullptr, total, PROT_READ, MAP_SHARED, fileno(f), 0);
    CHECK(m != MAP_FAILED);
    const uint8_t * p = static_cast<uint8_t *>(m);
    for (int i = 0; i < 3; ++i) {
        CHECK(memcmp(p, want.data(), total) == 0); // faults every page in, before and after a drop
        kasr_drop_consumed(p + off, len);
        for (size_t k = 0; k < 16; ++k) { // only pages wholly inside [off, off + len): 1..11
            CHECK(present(p + k * page) == (k < 1 || k > 11));
        }
    }
    kasr_drop_consumed(p + off, page); // shorter than two pages: left alone
    CHECK(memcmp(p, want.data(), total) == 0);
    kasr_drop_consumed(p + off, page);
    CHECK(present(p + page));
    munmap(m, total);
    fclose(f);
}

// Repeated resets of one unaligned buffer, with bytes on both sides left alone.
static void repeated(uint8_t * mem, size_t total, bool expect_handled) {
    uint8_t * p = mem + 64;
    const size_t n = total - 128;
    memset(mem, 0x5a, total);
    for (int i = 1; i <= 200; ++i) {
        memset(p, i, n);
        const bool handled = kasr_zero_by_discard(p, n);
        if (!handled) {
            CHECK(all(p, n, uint8_t(i))); // declined: left for the caller
            memset(p, 0, n);
        }
        CHECK(all(p, n, 0)); // no old data, discarded or cleared
        CHECK(handled == expect_handled);
        CHECK(all(mem, 64, 0x5a) && all(p + n, 64, 0x5a));
    }
}

int main() {
    const size_t page = sysconf(_SC_PAGESIZE);
    const size_t n = 64 * page;

    drop_consumed(page);

    // Heap memory, as ggml's CPU buffer type allocates it.
    void * heap = nullptr;
    CHECK(posix_memalign(&heap, 64, n) == 0);
    repeated(static_cast<uint8_t *>(heap), n, true);
    free(heap);

    // Shared and file-backed memory keep their contents across MADV_DONTNEED: must decline.
    uint8_t * shared = map(n, MAP_SHARED | MAP_ANONYMOUS, -1);
    repeated(shared, n, false);

    FILE * f = tmpfile();
    CHECK(f && ftruncate(fileno(f), n) == 0);
    for (int flags : {MAP_PRIVATE, MAP_SHARED}) {
        uint8_t * file = map(n, flags, fileno(f));
        repeated(file, n, false);
        munmap(file, n);
    }

    // A buffer that starts private and ends shared must decline as a whole.
    uint8_t * mixed = map(2 * n, MAP_PRIVATE | MAP_ANONYMOUS, -1);
    CHECK(mmap(mixed + n, n, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_ANONYMOUS | MAP_FIXED, -1, 0) == mixed + n);
    repeated(mixed, 2 * n, false);

    // Locked pages: madvise refuses, the caller clears. Skipped where mlock is not permitted.
    uint8_t * locked = map(4 * page, MAP_PRIVATE | MAP_ANONYMOUS, -1);
#ifdef __SANITIZE_ADDRESS__
    const bool can_lock = false; // ASan turns mlock into a no-op
#else
    const bool can_lock = mlock(locked, 4 * page) == 0;
#endif
    if (can_lock) {
        repeated(locked, 4 * page, false);
    } else {
        puts("locked pages: NOT RUN (mlock unavailable)");
    }

    // Too small to hold a whole page at any alignment.
    uint8_t small[128];
    memset(small, 1, sizeof(small));
    CHECK(!kasr_zero_by_discard(small, sizeof(small)) && all(small, sizeof(small), 1));

    // The point of the change: an unused context is not left resident, even after it was zero-filled at allocation.
    const size_t big = 4096 * page;
    uint8_t * cold = map(big, MAP_PRIVATE | MAP_ANONYMOUS, -1);
    for (int i = 0; i < 3; ++i) {
        memset(cold, 0x5a, big);
        clear(cold, big);
        unsigned char vec[4096];
        CHECK(mincore(cold, big, vec) == 0);
        CHECK(std::none_of(vec, vec + 4096, [](unsigned char v) { return v & 1; }));
    }
    CHECK(all(cold, big, 0));

    puts("kasr_zero_test: OK");
    return 0;
}
