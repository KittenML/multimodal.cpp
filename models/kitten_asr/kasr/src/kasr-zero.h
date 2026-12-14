// Page-level memory release for the CPU KV cache and the mmap-ed weights (Linux).
#pragma once

#if defined(__linux__) && !defined(__ANDROID__)
#include <sys/mman.h>
#include <unistd.h>

#include <cinttypes>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>

// Drop the whole pages inside a read-only FILE mapping; a later read faults them back from the file.
// Never pass anonymous memory: it would read back as zeros.
static inline void kasr_drop_consumed(const void * data, size_t size) {
    const long page = sysconf(_SC_PAGESIZE);
    if (page <= 0 || size < 2 * size_t(page)) {
        return;
    }
    const size_t head = (page - uintptr_t(data) % page) % page;
    madvise(const_cast<uint8_t *>(static_cast<const uint8_t *>(data)) + head, (size - head) / page * page,
            MADV_DONTNEED); // only advice: on failure the pages just stay
}

// Dropped pages read back as zeros only in private anonymous memory; shared and file mappings keep their contents.
// Anything that cannot be confirmed from /proc/self/maps counts as not private.
static inline bool kasr_private_anonymous(uintptr_t begin, uintptr_t end) {
    FILE * maps = fopen("/proc/self/maps", "re");
    if (!maps) {
        return false;
    }
    char * line = nullptr;
    size_t capacity = 0;
    while (begin < end && getline(&line, &capacity, maps) > 0) { // sorted by address
        uintptr_t low = 0, high = 0;
        char perms[5] = {};
        unsigned long long inode = 0;
        if (sscanf(line, "%" SCNxPTR "-%" SCNxPTR " %4s %*s %*s %llu", &low, &high, perms, &inode) != 4) {
            break;
        }
        if (high <= begin) {
            continue;
        }
        if (low > begin || strcmp(perms, "rw-p") != 0 || inode != 0) {
            break;
        }
        begin = high;
    }
    free(line);
    fclose(maps);
    return begin >= end;
}

// True: every byte of [data, data + size) now reads as zero. False: the caller must clear the buffer itself.
// The memory must not be pinned for device DMA; ggml's plain CPU buffers are not.
static inline bool kasr_zero_by_discard(void * data, size_t size) {
    const long page = sysconf(_SC_PAGESIZE);
    if (!data || page <= 0 || size < 2 * size_t(page)) {
        return false;
    }
    auto * base = static_cast<uint8_t *>(data);
    const size_t head = (page - uintptr_t(base) % page) % page;
    const size_t span = (size - head) / page * page;
    if (!kasr_private_anonymous(uintptr_t(base), uintptr_t(base) + size) ||
        madvise(base + head, span, MADV_DONTNEED) != 0) { // fails on locked pages
        return false;
    }
    memset(base, 0, head);
    memset(base + head + span, 0, size - head - span);
    return true;
}
#endif
