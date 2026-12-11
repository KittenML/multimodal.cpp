// SPDX-License-Identifier: GPL-3.0-only (Multimodal.cpp GPL build; Sano plugin)
// Out-of-process eSpeak-ng G2P: a pool of `sano_g2p_helper` processes, one request at a time each. eSpeak-ng keeps
// process-global state (one mutex per process), so N processes give N parallel phonemizers; it also keeps the
// GPL eSpeak library out of the serving process.
// Wire format on the helper's stdin/stdout (little-endian): request [u32 len][u8 flags: bit0 enforce limit][len
// bytes UTF-8]; reply [i32 status: 0 ok, 1 too long, 2 error][u32 n][n x i32 ids | n bytes message].
#pragma once
#include <condition_variable>
#include <cstdint>
#include <mutex>
#include <stdexcept>
#include <string>
#include <vector>

namespace sano {

class G2PPool {
public:
    G2PPool(const std::string & helper, const std::vector<std::string> & args, int n);
    ~G2PPool();
    /** Same contract as Frontend::encode (throws TooLong / std::runtime_error); thread-safe. */
    std::vector<int32_t> encode(const std::string & text, std::string * dropped = nullptr,
                                bool enforce_limit = true) const;
    int size() const { return static_cast<int>(procs_.size()); }

    struct HelperDied : std::runtime_error { using std::runtime_error::runtime_error; };

private:
    std::vector<int32_t> encode_once(const std::string & text, bool enforce_limit) const;
    struct Proc { int pid = -1, in = -1, out = -1; bool busy = false, dead = false; };
    void spawn(Proc & p) const;
    std::string helper_;
    std::vector<std::string> args_;
    mutable std::vector<Proc> procs_;
    mutable std::mutex mu_;
    mutable std::condition_variable cv_;
};

}  // namespace sano
