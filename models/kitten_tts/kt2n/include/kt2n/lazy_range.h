// A device address range reserved in one piece and backed by memory as it is needed (CUDA virtual memory management).
// Every byte's address is fixed when the range is reserved, so kernels and captured graphs do not change as it grows.
// The driver entry points come from the runtime (cudaGetDriverEntryPoint), so nothing links against libcuda.
// Not thread-safe.
#pragma once
#include <cstddef>
#include <memory>

#if !defined(KT2N_HIP)
#include <cuda.h>
#include <cuda_runtime.h>

#include <cstdint>
#include <type_traits>
#include <vector>
#endif

namespace kt2n {

#if defined(KT2N_HIP)
class LazyRange {
 public:
  static bool supported(int) { return false; }
  static std::unique_ptr<LazyRange> reserve(int, size_t) { return nullptr; }
  char* base() const { return nullptr; }
  bool map(size_t, size_t) { return false; }
  bool room(size_t) const { return false; }
  void mark() {}
  void keep_free(size_t) {}
  void trim() {}
};
#else
class LazyRange {
 public:
  // Device memory a growth leaves free for this process's other allocations and for other programs.
  static constexpr size_t kKeepFree = size_t(1) << 30;
  // A caller whose other buffers are already allocated can leave less.
  void keep_free(size_t bytes) { keep_ = bytes; }

  static bool supported(int device) {
    const Api* a = api();
    int yes = 0;
    return a && a->Attribute(&yes, CU_DEVICE_ATTRIBUTE_VIRTUAL_MEMORY_MANAGEMENT_SUPPORTED, device) == CUDA_SUCCESS && yes;
  }

  // nullptr: this GPU or driver cannot do it (the caller allocates the whole size as usual).
  static std::unique_ptr<LazyRange> reserve(int device, size_t bytes) {
    if (!supported(device)) return nullptr;
    std::unique_ptr<LazyRange> r(new LazyRange);
    r->device_ = device;
    CUmemAllocationProp p = r->prop();
    if (api()->Granularity(&r->granule_, &p, CU_MEM_ALLOC_GRANULARITY_RECOMMENDED) != CUDA_SUCCESS || !r->granule_)
      return nullptr;
    r->size_ = (bytes + r->granule_ - 1) / r->granule_ * r->granule_;
    if (api()->Reserve(&r->base_, r->size_, 0, 0, 0) != CUDA_SUCCESS) return nullptr;
    r->on_.assign(r->size_ / r->granule_, false);
    if (cudaStreamCreateWithFlags(&r->zero_, cudaStreamNonBlocking) != cudaSuccess) return nullptr;
    return r;
  }

  ~LazyRange() {
    drop(0);
    if (base_) api()->AddressFree(base_, size_);
    if (zero_) cudaStreamDestroy(zero_);
  }
  LazyRange(const LazyRange&) = delete;
  LazyRange& operator=(const LazyRange&) = delete;

  char* base() const { return reinterpret_cast<char*>(static_cast<uintptr_t>(base_)); }

  // trim() gives back what was mapped after mark(). The caller knows nothing reads that any more.
  void mark() { kept_ = pieces_.size(); }
  void trim() { drop(kept_); }

  // `bytes` more fit on the GPU with kKeepFree (or keep_free) left over. Ask before a growth of several map() calls.
  bool room(size_t bytes) const {
    size_t free_b = 0, total_b = 0;
    return cudaSetDevice(device_) == cudaSuccess && cudaMemGetInfo(&free_b, &total_b) == cudaSuccess &&
           free_b >= bytes + keep_;  // the query is of the current device
  }

  // Back [off, off + len) with zeroed memory (whole granules; ones already backed are kept). false: the GPU has no
  // room (kKeepFree or keep_free stays free). A false return takes nothing away from what was backed before.
  bool map(size_t off, size_t len) {
    if (!len) return true;
    if (off + len > size_) return false;
    for (size_t g = off / granule_, end = (off + len - 1) / granule_ + 1; g < end; ++g) {
      if (on_[g]) continue;
      size_t n = 1;
      while (g + n < end && !on_[g + n]) ++n;
      if (!back(g, n)) return false;
      g += n - 1;
    }
    return true;
  }

 private:
  struct Api {
    decltype(&::cuDeviceGetAttribute) Attribute = nullptr;
    decltype(&::cuMemGetAllocationGranularity) Granularity = nullptr;
    decltype(&::cuMemAddressReserve) Reserve = nullptr;
    decltype(&::cuMemAddressFree) AddressFree = nullptr;
    decltype(&::cuMemCreate) Create = nullptr;
    decltype(&::cuMemRelease) Release = nullptr;
    decltype(&::cuMemMap) Map = nullptr;
    decltype(&::cuMemUnmap) Unmap = nullptr;
    decltype(&::cuMemSetAccess) SetAccess = nullptr;
  };
  static const Api* api() {
    static const Api a = [] {
      Api x;
      auto get = [](const char* name, auto& fn) {
        void* p = nullptr;
        cudaDriverEntryPointQueryResult q = cudaDriverEntryPointSymbolNotFound;
        if (cudaGetDriverEntryPoint(name, &p, cudaEnableDefault, &q) == cudaSuccess && q == cudaDriverEntryPointSuccess)
          fn = reinterpret_cast<std::remove_reference_t<decltype(fn)>>(p);
      };
      get("cuDeviceGetAttribute", x.Attribute);
      get("cuMemGetAllocationGranularity", x.Granularity);
      get("cuMemAddressReserve", x.Reserve);
      get("cuMemAddressFree", x.AddressFree);
      get("cuMemCreate", x.Create);
      get("cuMemRelease", x.Release);
      get("cuMemMap", x.Map);
      get("cuMemUnmap", x.Unmap);
      get("cuMemSetAccess", x.SetAccess);
      return x;
    }();
    const bool all = a.Attribute && a.Granularity && a.Reserve && a.AddressFree && a.Create && a.Release && a.Map &&
                     a.Unmap && a.SetAccess;
    return all ? &a : nullptr;
  }

  struct Piece {
    CUdeviceptr at;
    size_t bytes;
    CUmemGenericAllocationHandle handle;
  };

  LazyRange() = default;

  void drop(size_t keep) {
    if (pieces_.size() <= keep) return;
    cudaDeviceSynchronize();  // unmapping does not wait for work that still reads the memory
    while (pieces_.size() > keep) {
      const Piece c = pieces_.back();
      pieces_.pop_back();
      api()->Unmap(c.at, c.bytes);
      api()->Release(c.handle);
      for (size_t g = (c.at - base_) / granule_, end = g + c.bytes / granule_; g < end; ++g) on_[g] = false;
    }
  }

  CUmemAllocationProp prop() const {
    CUmemAllocationProp p{};
    p.type = CU_MEM_ALLOCATION_TYPE_PINNED;
    p.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
    p.location.id = device_;
    return p;
  }

  bool back(size_t first, size_t n) {
    const size_t bytes = n * granule_;
    if (!room(bytes)) return false;
    const CUmemAllocationProp p = prop();
    Piece c{base_ + first * granule_, bytes, 0};
    if (api()->Create(&c.handle, bytes, &p, 0) != CUDA_SUCCESS) return false;
    CUmemAccessDesc access{};
    access.location = p.location;
    access.flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
    if (api()->Map(c.at, bytes, 0, c.handle, 0) != CUDA_SUCCESS) {
      api()->Release(c.handle);
      return false;
    }
    // The stream holds only these zeroes, so the wait is for them alone (nothing running on the GPU is waited for).
    if (api()->SetAccess(c.at, bytes, &access, 1) != CUDA_SUCCESS ||
        cudaMemsetAsync(reinterpret_cast<void*>(static_cast<uintptr_t>(c.at)), 0, bytes, zero_) != cudaSuccess ||
        cudaStreamSynchronize(zero_) != cudaSuccess) {
      api()->Unmap(c.at, bytes);
      api()->Release(c.handle);
      return false;
    }
    pieces_.push_back(c);
    for (size_t g = first; g < first + n; ++g) on_[g] = true;
    return true;
  }

  int device_ = 0;
  size_t keep_ = kKeepFree;
  size_t granule_ = 0, size_ = 0;
  CUdeviceptr base_ = 0;
  cudaStream_t zero_ = nullptr;
  std::vector<bool> on_;       // per granule: backed
  std::vector<Piece> pieces_;  // one per driver allocation
  size_t kept_ = 0;            // pieces_ at mark()
};
#endif

}  // namespace kt2n
