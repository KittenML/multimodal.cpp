#pragma once

// What this computer, or the container this process runs in, still has of its memory. Linux.

#ifndef _WIN32
#include <algorithm>
#include <cstdio>
#include <cstring>
#include <string>

namespace ltx25 {

// The first number in `file`, or the one after `key` on its line; `none` if there is none: no file, no such line, "max".
inline long long read_number(const std::string& file, const char* key = "", long long none = -1) {
    long long v = none;
    if (FILE* f = fopen(file.c_str(), "r")) {
        const size_t k = strlen(key);
        for (char line[128]; fgets(line, sizeof line, f);)
            if (!strncmp(line, key, k) && (!k || line[k] == ' ')) {
                if (sscanf(line + k, "%lld", &v) != 1) v = none;
                break;
            }
        fclose(f);
    }
    return v;
}
// f(directory) for this process's cgroup and each one above it. A line of /proc/self/cgroup is "0::/path" under cgroup
// v2; under v1 there is one such as "4:memory:/path" for each controller.
template <class F>
inline void each_cgroup(const std::string& root, const std::string& self, const std::string& controller, F f) {
    FILE* in = fopen(self.c_str(), "r");
    if (!in) return;
    for (char line[1024]; fgets(line, sizeof line, in);) {
        const std::string s(line, strcspn(line, "\n"));
        const size_t a = s.find(':'), b = a == std::string::npos ? a : s.find(':', a + 1);
        if (b == std::string::npos) continue;
        const std::string names = s.substr(a + 1, b - a - 1);
        if (!names.empty() && ("," + names + ",").find("," + controller + ",") == std::string::npos) continue;
        const std::string tree = names.empty() ? root : root + "/" + controller;
        for (std::string path = s.substr(b + 1);;) {
            f(tree + path);
            const size_t up = path.rfind('/');
            if (up == std::string::npos) break;
            path.resize(up);
        }
    }
    fclose(in);
}
// What this process may still take without swapping: MemAvailable, and in a container no more than the limit of its
// cgroup, or of one above, leaves. The cgroup's cache of files counts as free. `total`, if given, is lowered to the
// smallest of those limits.
inline size_t memory_left(const std::string& meminfo = "/proc/meminfo", const std::string& self = "/proc/self/cgroup",
                          const std::string& root = "/sys/fs/cgroup", size_t* total = nullptr) {
    long long left = std::max(read_number(meminfo, "MemAvailable:"), 0ll) << 10;
    each_cgroup(root, self, "memory", [&](const std::string& d) {
        long long max = read_number(d + "/memory.max"), high = read_number(d + "/memory.high"), used, cache;
        if (high >= 0 && (max < 0 || high < max)) max = high;
        const std::string stat = d + "/memory.stat";
        if (max >= 0) {
            used = read_number(d + "/memory.current", "", 0);
            cache = read_number(stat, "active_file", 0) + read_number(stat, "inactive_file", 0);
        } else if ((max = read_number(d + "/memory.limit_in_bytes")) >= 0) {  // v1, where no limit is a huge number
            used = read_number(d + "/memory.usage_in_bytes", "", 0);
            cache = read_number(stat, "total_active_file", 0) + read_number(stat, "total_inactive_file", 0);
        } else
            return;
        left = std::min(left, std::max(max - std::max(used - cache, 0ll), 0ll));  // v1 without a limit: a huge max
        if (total) *total = std::min(*total, (size_t)max);
    });
    return (size_t)left;
}

}  // namespace ltx25
#endif
