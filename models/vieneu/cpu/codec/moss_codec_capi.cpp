// internal C ABI of the native MOSS codec, for parity tests and benches (ctypes). Not the product ABI.
#include <pthread.h>
#include <sched.h>

#include <atomic>
#include <string>
#include <vector>

#include "moss_codec.h"
#include "../../../../kernels/cpu/vieneu/vn_kernels.h"

#ifdef VCMC_STANDALONE
namespace vn {
void Pool::pin_self(int t) const {
  if (t < (int)cpus_.size() && cpus_[t] >= 0) {
    cpu_set_t s;
    CPU_ZERO(&s);
    CPU_SET(cpus_[t], &s);
    pthread_setaffinity_np(pthread_self(), sizeof(s), &s);
  }
}
}  // namespace vn
#endif

namespace {
// Par on a vn::Pool with dynamic task claiming.
struct PoolPar final : vcmc::Par {
  vn::Pool* pool;
  explicit PoolPar(vn::Pool* p) : pool(p) {}
  int threads() const override { return pool->size(); }
  void run(int n, const std::function<void(int)>& f) override {
    if (n <= 1 || pool->size() == 1) {
      for (int i = 0; i < n; ++i) f(i);
      return;
    }
    std::atomic<int> next{0};
    pool->run([&](int, int) {
      for (int i; (i = next.fetch_add(1, std::memory_order_relaxed)) < n;) f(i);
    });
  }
};
std::string g_err;
}  // namespace

struct vcmc_handle {
  std::unique_ptr<vcmc::Codec> codec;
  std::unique_ptr<vn::Pool> pool;
};

extern "C" {
const char* vcmc_last_error() { return g_err.c_str(); }
vcmc_handle* vcmc_load(const char* pack, const int* cpus, int ncpus) {
  auto h = new vcmc_handle();
  h->codec = vcmc::Codec::load(pack, &g_err);
  if (!h->codec) { delete h; return nullptr; }
  std::vector<int> c(cpus, cpus + (ncpus > 0 ? ncpus : 0));
  if (c.empty()) c.push_back(-1);
  h->pool.reset(new vn::Pool(c));
  return h;
}
void vcmc_free(vcmc_handle* h) { delete h; }
void* vcmc_stream_new(vcmc_handle* h) { return h->codec->new_stream().release(); }
void vcmc_stream_free(void* s) { vcmc::destroy_stream((vcmc::Stream*)s); }
// threads: 0 = serial, else the pool
int vcmc_decode(vcmc_handle* h, void* s, const int32_t* codes, int n, float* mono, float* stereo, int use_pool) {
  if (use_pool) {
    PoolPar par(h->pool.get());
    h->codec->decode(*(vcmc::Stream*)s, codes, n, mono, stereo, par);
  } else {
    vcmc::SerialPar par;
    h->codec->decode(*(vcmc::Stream*)s, codes, n, mono, stereo, par);
  }
  return n;
}
size_t vcmc_weight_bytes(vcmc_handle* h) { return h->codec->weight_bytes(); }
}
