// vcpk_entries (vcpk.h): the entry table of a VCPK or GGUF pack.
#include "vcpk.h"

#include "../../turbo/gguf_table.h"

namespace vcvn {

bool vcpk_entries(const char* b, size_t size, std::vector<VcpkEntry>* out, std::string* why) try {
  auto fail = [&](const char* m) {
    *why = m;
    return false;
  };
  if (turbo_gguf::is_gguf(b, size)) {
    const turbo_gguf::Table t = turbo_gguf::table(reinterpret_cast<const uint8_t*>(b), size, size);
    for (const auto& [name, s] : t.tensors) {
      VcpkEntry e{};
      if (name.size() >= sizeof(e.name)) return fail("tensor name too long in");
      std::memcpy(e.name, name.data(), name.size());
      if (s.type != 0 && s.type != 30 && s.type != 26 && s.type != 24) return fail("unsupported tensor type in");
      e.dtype = s.type == 0 ? 0 : s.type == 24 ? 2 : 1;  // VCPK's 1 is bf16 in the LM pack, int32 elsewhere
      e.ndim = (uint32_t)s.shape.size();
      for (size_t i = 0; i < s.shape.size(); ++i) e.shape[i] = (uint64_t)s.shape[i];
      e.offset = s.offset;
      e.nbytes = s.nbytes;
      out->push_back(e);
    }
    return true;
  }
  if (size < 16 || std::memcmp(b, "VCPKv001", 8) != 0) return fail("not a VCPK or GGUF pack:");
  uint64_t n = 0;
  std::memcpy(&n, b + 8, 8);
  if (n > (size - 16) / sizeof(VcpkEntry)) return fail("truncated pack:");
  for (uint64_t i = 0; i < n; ++i) {
    VcpkEntry e;
    std::memcpy(&e, b + 16 + i * sizeof(VcpkEntry), sizeof(VcpkEntry));
    if (e.offset > size || e.nbytes > size - e.offset) return fail("tensor out of range in");
    e.name[63] = 0;
    out->push_back(e);
  }
  return true;
} catch (const std::exception& e) {
  *why = std::string(e.what()) + ":";
  return false;
}

}  // namespace vcvn
