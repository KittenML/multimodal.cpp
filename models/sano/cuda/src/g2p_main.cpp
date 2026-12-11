// SPDX-License-Identifier: GPL-3.0-only (Multimodal.cpp GPL build; Sano plugin)
// sano_g2p_helper --pack DIR --espeak-lib LIB --espeak-data DIR: the eSpeak-ng front end as a child process
// (protocol in g2p_helper.h). One request at a time; exits on EOF.
#include "frontend.h"
#include "pack.h"

#include <unistd.h>

#include <cstdint>
#include <cstdio>
#include <map>
#include <string>
#include <vector>

using namespace sano;

static bool rd(void * p, size_t n) {
    auto * c = static_cast<char *>(p);
    while (n) { const ssize_t r = ::read(0, c, n); if (r <= 0) return false; c += r; n -= static_cast<size_t>(r); }
    return true;
}
static bool wr(const void * p, size_t n) {
    auto * c = static_cast<const char *>(p);
    while (n) { const ssize_t w = ::write(1, c, n); if (w <= 0) return false; c += w; n -= static_cast<size_t>(w); }
    return true;
}

int main(int argc, char ** argv) {
    std::map<std::string, std::string> a;
    for (int i = 1; i + 1 < argc; i += 2) a[argv[i]] = argv[i + 1];
    try {
        Pack pack = load_pack(a.at("--pack"));
        Frontend fe(a.at("--espeak-lib"), a.at("--espeak-data"), pack.config.at("espeak_voice"), pack.phoneme_ids,
                    pack.cfg_i("duration_max_tokens"));
        for (;;) {
            uint32_t len = 0;
            uint8_t flags = 0;
            if (!rd(&len, 4) || !rd(&flags, 1)) return 0;
            std::string text(len, '\0');
            if (len && !rd(text.data(), len)) return 0;
            int32_t status = 0;
            std::vector<int32_t> ids;
            std::string msg;
            try {
                ids = fe.encode(text, nullptr, (flags & 1) != 0);
            } catch (const TooLong & e) {
                status = 1;
                msg = e.what();
            } catch (const std::exception & e) {
                status = 2;
                msg = e.what();
            }
            const uint32_t n = status == 0 ? static_cast<uint32_t>(ids.size()) : static_cast<uint32_t>(msg.size());
            if (!wr(&status, 4) || !wr(&n, 4)) return 0;
            if (status == 0 ? !wr(ids.data(), ids.size() * 4) : !wr(msg.data(), msg.size())) return 0;
        }
    } catch (const std::exception & e) {
        std::fprintf(stderr, "sano_g2p_helper: %s\n", e.what());
        return 2;
    }
}
