// Kyutai pack identifiers. Writers emit multimodal.*; readers also accept the legacy voicecpp.* of published packs.
#pragma once
#include <string>

namespace mm_kyutai {

// kyutai_pack.json (CPU) and pack.json (HIP) "schema".
inline bool pack_schema_ok(const std::string& s) { return s == "multimodal.kyutai.pack.v1" || s == "voicecpp.kyutai.pack.v1"; }
// config.json (CUDA) "format".
inline bool pack_format_ok(const std::string& s) { return s == "multimodal-kyutai-pack/1" || s == "voicecpp-kyutai-pack/1"; }

}  // namespace mm_kyutai
