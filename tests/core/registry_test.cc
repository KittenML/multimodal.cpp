#include <cstdlib>
#include <fstream>
#include <sstream>

#include "vc/kernel_registry.h"
#include "vc/registry.h"
#include "mm_test.h"

namespace {
const char* kLanes = R"({
  "schema": "multimodal.lanes.v1",
  "entries": [
    {"model": "m", "lane": "nvidia-rtx3060", "mode": "default", "backend": "vck-cuda", "tier": "X", "status": "active",
     "evidence": "S1-1"},
    {"model": "m", "lane": "nvidia-rtx3060", "mode": "p-int8", "backend": "vck-cuda", "tier": "P", "status": "active"},
    {"model": "m", "lane": "*", "backend": "ort-cpu", "tier": "X", "status": "active", "options": {"threads": 4}},
    {"model": "m", "lane": "amd-rx7900xtx", "backend": "vck-hip", "tier": "X", "status": "skipped",
     "reason": "PRG-09 arm did not build"}
  ]})";
}

TEST(resolve_order) {
  vc::LanesTable t;
  std::vector<std::string> warnings;
  vc::Status s = vc::LanesTable::parse(kLanes, &t, &warnings);
  CHECK(s.ok());
  CHECK(warnings.empty());
  const vc::LaneEntry* e = t.resolve("m", "nvidia-rtx3060", "default");
  CHECK(e && e->backend == "vck-cuda" && e->evidence == "S1-1");
  e = t.resolve("m", "nvidia-rtx3060", "p-int8");
  CHECK(e && e->tier == "P");
  e = t.resolve("m", "nvidia-rtx3060", "stream");  // falls back to the lane's default mode
  CHECK(e && e->mode == "default" && e->lane == "nvidia-rtx3060");
  e = t.resolve("m", "cpu-zen2-6c", "default");    // falls back to the wildcard lane
  CHECK(e && e->backend == "ort-cpu" && e->options_json == "{\"threads\":4}");
  CHECK(t.resolve("m", "amd-rx7900xtx", "default") == nullptr);  // skipped never resolves
  CHECK(t.resolve("other", "nvidia-rtx3060", "default") == nullptr);
}

TEST(rejects_bad_tables) {
  vc::LanesTable t;
  CHECK(!vc::LanesTable::parse(R"({"schema":"x","entries":[]})", &t).ok());
  CHECK(!vc::LanesTable::parse(R"({"schema":"multimodal.lanes.v1","entries":[{"model":"m"}]})", &t).ok());
  CHECK(!vc::LanesTable::parse(R"({"schema":"multimodal.lanes.v1","entries":[
    {"model":"m","lane":"l","backend":"b","tier":"Q","status":"active"}]})", &t).ok());
  CHECK(!vc::LanesTable::parse(R"({"schema":"multimodal.lanes.v1","entries":[
    {"model":"m","lane":"l","backend":"b","tier":"X","status":"skipped"}]})", &t).ok());
  CHECK(!vc::LanesTable::parse(R"({"schema":"multimodal.lanes.v1","entries":[
    {"model":"m","lane":"l","backend":"b","tier":"X","status":"active"},
    {"model":"m","lane":"l","backend":"c","tier":"X","status":"active"}]})", &t).ok());
  std::vector<std::string> w;
  CHECK(vc::LanesTable::parse(R"({"schema":"multimodal.lanes.v1","entries":[
    {"model":"m","lane":"l","backend":"b","tier":"X","status":"active","colour":"red"}]})", &t, &w).ok());
  CHECK(w.size() == 1);
}

TEST(loads_published_legacy_lane_table) {
  constexpr auto table = R"({"schema":"voicecpp.lanes.v1","entries":[
    {"model":"indic-conformer","lane":"*","mode":"ort-cpu","backend":"ort-cpu","tier":"X","status":"active"}]})";
  vc::LanesTable t;
  CHECK(vc::LanesTable::parse(table, &t).ok());
  const auto* e = t.resolve("indic-conformer", "cpu-x86_64", "ort-cpu");
  CHECK(e && e->backend == "ort-cpu");
}

TEST(repo_lanes_json_parses_and_matches_builtin) {
  const char* src = std::getenv("MM_SOURCE_DIR");
  CHECK(src != nullptr);
  if (!src) return;
  vc::LanesTable t;
  vc::Status s = vc::LanesTable::load_file(std::string(src) + "/config/lanes.json", &t);
  if (!s.ok()) std::printf("  %s\n", s.message.c_str());
  CHECK(s.ok());
  const auto& builtin = vc::LanesTable::builtin();
  CHECK(t.resolve("indic-conformer", "cpu-arm64", "default") == nullptr);
  const vc::LaneEntry* native_indic = builtin.resolve("indic-conformer", "cpu-arm64", "default");
#if defined(__APPLE__) && defined(__aarch64__)
  CHECK(native_indic && native_indic->backend == "vcn-arm64" && native_indic->tier == "X");
#else
  CHECK(native_indic == nullptr);
#endif
  for (const auto& b : builtin.entries()) {
    // The portable cpu-arm64 lane also covers Linux, so the Apple route is built-in only.
    if (&b == native_indic) continue;
    const vc::LaneEntry* e = t.resolve(b.model, b.lane, b.mode);
    CHECK(e != nullptr);
    if (e) CHECK(e->backend == b.backend && e->tier == b.tier);
  }
}

TEST(builtin_plugins_registered) {
  auto& r = vc::ModelRegistry::instance();
  CHECK(r.find("stub-tts") != nullptr);
  CHECK(r.find("stub-asr") != nullptr);
  CHECK(r.find("nope") == nullptr);
  size_t n = 99;
  const vc::KernelEntry* k = vc::kernel_table(&n);
  CHECK(k != nullptr);
  // lanes register kernels now; every entry must be complete and findable by (family, name, hw).
  for (size_t i = 0; i < n; ++i) {
    CHECK(k[i].family && k[i].name && k[i].hw && k[i].launcher && k[i].dtypes && k[i].determinism);
    CHECK(vc::find_kernel(k[i].family, k[i].name, k[i].hw) == &k[i]);
  }
  CHECK(k[n].family == nullptr);  // terminator
}

TEST_MAIN
