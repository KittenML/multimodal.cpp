#pragma once
#include "backend/backend.hpp"
#include <cstring>
#include <memory>
#include <unordered_map>

// While a WeightShare is alive, upload_weight() gives identical weights of one model one device copy: an ALBERT
// text encoder lists one layer's weights 12 times, and a dense int8 matrix can be both a layer's packed and raw
// copy. CUDA and HIP only; an uploaded weight is never written again.
class WeightShare {
public:
    struct Entry { const void* src; std::shared_ptr<Buffer> device; Buffer host; };
    std::unordered_multimap<size_t, Entry> by_size;
    WeightShare() : previous_(active()) { active() = this; }
    ~WeightShare() { active() = previous_; }
    WeightShare(const WeightShare&) = delete;
    static WeightShare*& active() { static thread_local WeightShare* share = nullptr; return share; }
private:
    WeightShare* previous_;
};

// `src` must stay valid while the WeightShare is alive; pass the owning host Buffer as `host` when the caller is
// about to replace it with the result.
inline Buffer upload_weight(Allocator& alloc, const void* src, size_t n, Buffer* host = nullptr) {
    WeightShare* share = WeightShare::active();
    const bool gpu = alloc.mem_space() == MemSpace::CUDA || alloc.mem_space() == MemSpace::HIP;
    if (!share || !gpu || n == 0) {
        Buffer d = alloc.make_buffer(n);
        alloc.copy_h2d(d.ptr(), src, n);
        return d;
    }
    std::shared_ptr<Buffer> device;
    const auto same = share->by_size.equal_range(n);
    for (auto it = same.first; it != same.second && !device; ++it)
        if (std::memcmp(it->second.src, src, n) == 0) device = it->second.device;
    if (!device) {
        device = std::make_shared<Buffer>(alloc.make_buffer(n));
        alloc.copy_h2d(device->ptr(), src, n);
        share->by_size.emplace(n, WeightShare::Entry{src, device, host ? std::move(*host) : Buffer{}});
    }
    void* ptr = device->ptr();
    const MemSpace where = device->where();
    return Buffer(ptr, n, where, [device](void*) mutable { device.reset(); });
}
