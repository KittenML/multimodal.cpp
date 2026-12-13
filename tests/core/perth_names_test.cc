// The Turbo and GGML Perth readers and the Kyutai pack predicates accept multimodal.* and the legacy voicecpp.*;
// for the Perth key the new name wins, even when empty.
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <string>
#include <utility>
#include <vector>

#include "vc/gguf_fallback.h"

#include "../../models/ggml_tts/perth.h"
#include "../../models/kyutai/pack_names.h"
#include "../../models/turbo/gguf_read.h"

namespace {

template <class T>
void put(std::string& s, T v) { s.append(reinterpret_cast<const char*>(&v), sizeof v); }
void str(std::string& s, const std::string& v) { put<uint64_t>(s, v.size()); s += v; }

// Smallest GGUF with one 1x1x1 Perth conv plus the given metadata strings. `weight` retypes perth.c0_w (32 elements in
// a 64-byte slot); `exact` adds audiocpp.tensor_ranks / shapes to the names.
std::string gguf(const std::vector<std::pair<std::string, std::string>>& kv, uint32_t weight = 0, bool exact = false) {
  const char* names[] = {"perth.c0_w", "perth.c0_b", "perth.c0_g"};
  std::string s = "GGUF";
  put<uint32_t>(s, 3); put<uint64_t>(s, 3); put<uint64_t>(s, kv.size() + (exact ? 3 : 1));
  for (const auto& [k, v] : kv) { str(s, k); put<uint32_t>(s, 8); str(s, v); }
  str(s, "audiocpp.tensor_names"); put<uint32_t>(s, 9); put<uint32_t>(s, 8); put<uint64_t>(s, 3);
  for (const char* n : names) str(s, n);
  if (exact) {
    str(s, "audiocpp.tensor_ranks"); put<uint32_t>(s, 9); put<uint32_t>(s, 5); put<uint64_t>(s, 3);
    for (int i = 0; i < 3; ++i) put<int32_t>(s, 2);
    str(s, "audiocpp.tensor_shapes"); put<uint32_t>(s, 9); put<uint32_t>(s, 11); put<uint64_t>(s, 6);
    for (int64_t d : {1, 1, 1, 1, 1, 6}) put(s, d);
  }
  for (int i = 0; i < 3; ++i) {
    str(s, names[i]); put<uint32_t>(s, 1); put<uint64_t>(s, i == 2 ? 6 : i == 0 && weight ? 32 : 1);
    put<uint32_t>(s, i == 2 ? 26 : i == 0 ? weight : 0); put<uint64_t>(s, i * 64);
  }
  s.resize((s.size() + 31) / 32 * 32);
  const std::string data(128, '\0');
  std::string geom;
  for (int32_t g : {1, 1, 1, 1, 0, 1}) put(geom, g);
  return s + data + geom;
}

// Stands in for the GGML graph plugin: records that the hand-tuned route handed the pack over.
struct Graph : vc::ModelPlugin {
  int loads = 0;
  const char* name() const override { return "perth-test-graph"; }
  int32_t task() const override { return 0; }
  uint32_t caps() const override { return 0; }
  vc::Status load(const vc::LoadContext&, std::unique_ptr<vc::ModelInstance>*) override { ++loads; return {}; }
};

void check(bool ok, const char* what) {
  if (!ok) { std::fprintf(stderr, "FAIL: %s\n", what); std::exit(1); }
}

}  // namespace

int main() {
  const std::string meta = R"({"subband":1,"n_fft":4,"hop":1})";
  const std::string now = "multimodal.perth", old = "voicecpp.perth";
  const auto run = [](const std::vector<std::pair<std::string, std::string>>& kv, const std::string& want) {
    const std::string bytes = gguf(kv);
    const auto f = turbo_gguf::parse(reinterpret_cast<const uint8_t*>(bytes.data()), bytes.size());
    check(f.perth_meta == want, "gguf_read.h metadata");
  };
  run({{now, meta}}, meta);
  run({{old, meta}}, meta);
  run({{now, meta}, {old, "stale"}}, meta);
  run({{old, "stale"}, {now, meta}}, meta);
  run({{now, ""}, {old, "{}"}}, "");
  run({{old, "{}"}, {now, ""}}, "");
  run({}, "");

  // Names without ranks/shapes are enough for the hand-tuned reader: shapes are then the reversed ggml dims.
  for (const bool exact : {false, true}) {
    const std::string bytes = gguf({{now, meta}}, 0, exact);
    const auto f = turbo_gguf::parse(reinterpret_cast<const uint8_t*>(bytes.data()), bytes.size());
    check(f.at("perth.c0_g").shape == (exact ? std::vector<int64_t>{1, 6} : std::vector<int64_t>{6}),
          "gguf_read.h shapes");
  }

  // The hand-tuned reader rejects Q5_0 and Q6_K (the migrator copies them): the plugin's fallback must take the pack.
  static Graph graph;
  vc::ModelRegistry::instance().add(&graph);
  for (const uint32_t type : {0u, 6u, 14u}) {
    const std::string bytes = gguf({{now, meta}}, type);
    bool rejected = false;
    try {
      turbo_gguf::parse(reinterpret_cast<const uint8_t*>(bytes.data()), bytes.size());
    } catch (const std::runtime_error& e) {
      rejected = std::string(e.what()) == "unsupported GGUF tensor type " + std::to_string(type);
    }
    check(rejected == (type != 0), "gguf_read.h types");
    std::ofstream("perth_names_test.gguf", std::ios::binary) << bytes;
    mm_model_desc desc{};
    desc.pack = "perth_names_test.gguf";
    vc::LoadContext ctx;
    ctx.desc = &desc;
    vc::Status status;
    std::unique_ptr<vc::ModelInstance> instance;
    const int before = graph.loads;
    check(vc::load_graph_fallback(ctx, {0, 1, 8, 26}, "chatterbox-turbo", graph.name(), &status, &instance) == (type != 0) &&
              graph.loads - before == (type != 0),
          "graph fallback");
  }

  // GGML reader (models/ggml_tts/perth.cc): unchanged, loads neither name.
  for (const auto& name : {now, old}) {
    std::ofstream("perth_names_test.gguf", std::ios::binary) << gguf({{name, meta}});
    vc::ggml_tts::Perth p;
    std::string why;
    check(!p.load("perth_names_test.gguf", &why) && why.empty(), "ggml_tts/perth.cc must not load");
  }
  std::remove("perth_names_test.gguf");

  using mm_kyutai::pack_format_ok;
  using mm_kyutai::pack_schema_ok;
  check(pack_schema_ok("multimodal.kyutai.pack.v1") && pack_schema_ok("voicecpp.kyutai.pack.v1"), "kyutai schema");
  check(!pack_schema_ok("") && !pack_schema_ok("multimodal-kyutai-pack/1"), "kyutai schema reject");
  check(pack_format_ok("multimodal-kyutai-pack/1") && pack_format_ok("voicecpp-kyutai-pack/1"), "kyutai format");
  check(!pack_format_ok("") && !pack_format_ok("multimodal.kyutai.pack.v1"), "kyutai format reject");
  return 0;
}
