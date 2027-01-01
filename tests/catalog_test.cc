#include "catalog.h"
#include "vc/platform/usable_cpus.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <map>
#include <set>
#include <stdexcept>
#include <tuple>

using mm::json;

static void require(bool condition, std::string_view message) {
  if (!condition) throw std::runtime_error(std::string(message));
}

static const mm::Model& find(const mm::Catalog& catalog, std::string_view id) {
  const auto* model = catalog.find(id);
  if (!model) throw std::runtime_error("model missing from catalog: " + std::string(id));
  return *model;
}

static void test_voice_packs(const mm::Model& sano) {
  const auto& amy = sano.precisions.at("f32");
  require(mm::with_voice(amy, "") == &amy && mm::with_voice(amy, "Amy") == &amy &&
              mm::with_voice(amy, "default") == &amy,
          "Sano's default selections must keep the original precision");

  struct Fixture {
    std::filesystem::path dir;
    ~Fixture() {
      std::error_code error;
      std::filesystem::remove_all(dir, error);
    }
  };
  const auto stamp = std::chrono::steady_clock::now().time_since_epoch().count();
  const auto dir = std::filesystem::temp_directory_path() / ("mm-voice-packs-" + std::to_string(stamp));
  require(std::filesystem::create_directory(dir), "could not create the voice-pack fixture directory");
  const Fixture fixture{dir};
  auto manifest = sano.manifest;
  manifest["params"]["voice"]["values"] = {"amy", "default", "hfc", "cs", "id", "vi"};
  manifest["voice_catalog"].push_back({{"id", "hfc-alias"}, {"canonical_id", "hfc"},
                                        {"language", "en_US"}, {"license", nullptr}});
  bool marked_pending = false;
  for (auto& voice : manifest["voice_catalog"]) {
    if (voice.value("id", "") == "ar") {
      voice["blocker"] = "fixture pending voice blocker";
      marked_pending = true;
    }
  }
  require(marked_pending, "pending voice missing from fixture");
  auto& base_entry = manifest["precisions"]["f32"];
  const std::vector<std::string> cpu_files = {"SanoTTS-GGUF/amy/amy-f32.gguf", "SanoTTS-GGUF/amy/config.json",
      "SanoTTS-GGUF/espeak/NOTICE.md", "SanoTTS-GGUF/espeak/espeak-ng-data.tar"};
  const std::vector<std::string> cuda_files = {"SanoTTS-GGUF/cuda/sano-amy-f16.gguf",
      "SanoTTS-GGUF/espeak/NOTICE.md", "SanoTTS-GGUF/espeak/espeak-ng-data.tar"};
  base_entry["backend_file_sets"] = {
      {"cpu-family", {{"backends", {"cpu", "rocm"}}, {"files", cpu_files}}},
      {"cuda", {{"backends", {"cuda"}}, {"files", cuda_files}}}};
  auto& packs = manifest["precisions"]["f32"]["voice_packs"];
  const auto id_pack = packs.at("id"), vi_pack = packs.at("vi");
  packs = json::object();
  packs["id"] = id_pack;
  packs["vi"] = vi_pack;
  auto& hfc_pack = packs["hfc"];
  hfc_pack["files"] = {"voices/hfc.gguf", "voices/hfc.json", "shared/espeak.tar"};
  hfc_pack["backends"] = {"cpu"};
  hfc_pack["cpu_platforms"] = {"linux-x86_64"};
  hfc_pack["server_config"]["options"] = {{"gguf", "$file:voices/hfc.gguf"},
                                          {"config", "$file:voices/hfc.json"},
                                          {"espeak_data", "$file:shared/espeak.tar"}};
  auto& cs_pack = packs["cs"];
  cs_pack["files"] = {"voices/cs.gguf"};
  cs_pack["backends"] = {"cpu", "cuda"};
  cs_pack["backend_platforms"]["cuda"] = {"linux-x86_64"};
  {
    std::ofstream output(dir / "sano.json");
    output << manifest.dump();
    require(bool(output), "could not write the voice-pack fixture");
  }
  mm::override_cpu_platform("linux-x86_64");
  const auto linux_catalog = mm::Catalog::load(dir);
  mm::override_cpu_platform("windows");
  const auto windows_catalog = mm::Catalog::load(dir);
  mm::override_cpu_platform("");

  const auto& linux_sano = find(linux_catalog, "sano-amy");
  const auto& linux_base = linux_sano.precisions.at("f32");
  const auto* cpu = mm::with_backend_files(linux_base, "cpu");
  const auto* rocm = mm::with_backend_files(linux_base, "rocm");
  const auto* cuda = mm::with_backend_files(linux_base, "cuda");
  require(cpu && cpu == rocm && cuda && cuda != cpu && cpu->backend_file_set == "cpu-family" &&
              cuda->backend_file_set == "cuda" && cpu->files == cpu_files && cuda->files == cuda_files &&
              !mm::with_backend_files(linux_base, "metal") && mm::with_backend_files(*cpu, "rocm") == cpu &&
              !mm::with_backend_files(*cpu, "cuda"),
          "backend sets must project exact files and share stable identity for the same artifact set");
  const auto* real_cpu = mm::with_backend_files(amy, "cpu");
  require(real_cpu && real_cpu->backend_file_set == "f32" && real_cpu->files == cpu_files,
          "the published Sano CPU selection must use the F32 pack and shared files");
  require(mm::with_voice(linux_base, "amy") == &linux_base &&
              mm::with_backend_files(*mm::with_voice(linux_base, "default"), "cpu") == cpu &&
              mm::with_backend_files(*mm::with_voice(linux_base, "hfc"), "cpu") == mm::with_voice(linux_base, "hfc"),
          "default aliases must stay compatible, and other voice packs must not inherit Amy sets");
  const std::set<std::string> cpu_cached(cpu_files.begin(), cpu_files.end());
  const std::set<std::string> cuda_cached(cuda_files.begin(), cuda_files.end());
  auto combined = cpu_cached;
  combined.insert(cuda_cached.begin(), cuda_cached.end());
  require(mm::phone_precision_cached(*cpu, cpu_cached) && !mm::phone_precision_cached(*cuda, cpu_cached) &&
              mm::phone_precision_cached(*cuda, cuda_cached) && !mm::phone_precision_cached(*cpu, cuda_cached) &&
              mm::phone_precision_cached(*cpu, combined) && mm::phone_precision_cached(*cuda, combined),
          "selected file projection must recognize its own and legacy combined inventories");
  require(mm::runner_config(linux_sano, *cpu, "cpu", dir) == mm::runner_config(linux_sano, linux_base, "cpu", dir) &&
              mm::runner_config(linux_sano, *cuda, "cuda", dir) == mm::runner_config(linux_sano, linux_base, "cuda", dir),
          "a file projection must not alter runner configuration");
  require(linux_base.files == amy.files && linux_base.server_config == amy.server_config,
          "alternate voices must preserve the existing Amy assets and config");
  const auto* hfc = mm::with_voice(linux_base, "HFC");
  require(mm::select_voice_pack(linux_sano, linux_base, "hfc-alias") == hfc,
          "a voice alias must use the canonical pack and its license");
  require(hfc && mm::download_license_notice(linux_sano, *hfc) == "voice license unverified" &&
              mm::download_license_notice(linux_sano, linux_base).starts_with("GPL-3.0:"),
          "voice packs must use their own terms without changing Amy's notice");
  auto licensed = linux_sano;
  for (auto& voice : licensed.manifest["voice_catalog"])
    if (voice.at("id") == "hfc") voice["license"] = "CC-BY-4.0";
  require(mm::download_license_notice(licensed, *hfc).starts_with("CC-BY-4.0:"),
          "a listed voice license must replace the model license");
  require(hfc && hfc->voice == "hfc" && hfc->tag == "f32" && hfc->backends == std::vector<std::string>{"cpu"} &&
              hfc->files == std::vector<std::string>{"voices/hfc.gguf", "voices/hfc.json", "shared/espeak.tar"},
          "an alternate voice must project just its own full file list and eligible backends");
  require(!mm::with_voice(linux_base, "unknown") && !mm::with_voice(*hfc, "amy"),
          "an absent voice must not fall back to a different pack");
  const auto entry = mm::runner_config(linux_sano, *hfc, "cpu", dir).at("models").at(0);
  require(entry.at("default_voice") == "hfc" && entry.at("name") == "sano" &&
              std::filesystem::path(entry.at("options").at("gguf").get<std::string>()) == dir / "voices/hfc.gguf" &&
              std::filesystem::path(entry.at("options").at("espeak_data").get<std::string>()) == dir / "shared/espeak.tar",
          "a projected config must resolve its own files and preserve the public runner name");
  const auto& windows_base = find(windows_catalog, "sano").precisions.at("f32");
  const auto* windows_hfc = mm::with_voice(windows_base, "hfc");
  const auto* windows_cs = mm::with_voice(windows_base, "cs");
  require(windows_hfc && windows_hfc->backends.empty() && windows_hfc->cpu_elsewhere &&
              windows_cs && windows_cs->backends == std::vector<std::string>{"cpu"} &&
              mm::with_voice(windows_base, "amy") == &windows_base,
          "voice-specific platform restrictions must not change the original selection or advertise an unavailable backend");
  const auto voice_row = [](const std::string& show, const std::string& id) {
    const auto start = show.find("\n" + id + " ");
    require(start != std::string::npos, "voice missing from show: " + id);
    return show.substr(start, show.find('\n', start + 1) - start);
  };
  const auto linux_show = mm::render_show(linux_sano);
  const auto windows_show = mm::render_show(find(windows_catalog, "sano"));
  require(voice_row(linux_show, "amy").find("GPL-3.0 (Installed Amy pack)") != std::string::npos &&
              voice_row(linux_show, "hfc").find("unverified") != std::string::npos,
          "show must give the scope of a listed voice license and keep unknown terms unverified");
  for (const auto* id : {"hfc", "id", "vi"}) {
    require(voice_row(linux_show, id).find("available") != std::string::npos,
            "supported voice must remain available in show");
    require(voice_row(windows_show, id).find("CPU: linux-x86_64 only") != std::string::npos,
            "show must explain the voice pack CPU platform restriction");
  }
  require(voice_row(windows_show, "ar").find("fixture pending voice blocker") != std::string::npos,
          "an unimplemented voice must keep its catalog blocker");
  const auto reject_sets = [&](const json& sets) {
    auto invalid = manifest;
    invalid["precisions"]["f32"]["backend_file_sets"] = sets;
    { std::ofstream output(dir / "sano.json"); output << invalid.dump(); }
    try { (void)mm::Catalog::load(dir); }
    catch (const std::exception&) { return; }
    throw std::runtime_error("invalid backend file sets were accepted");
  };
  auto invalid = base_entry.at("backend_file_sets");
  invalid["cuda"]["files"].push_back("not-listed.gguf"); reject_sets(invalid);
  invalid = base_entry.at("backend_file_sets"); invalid["cuda"]["backends"].push_back("cpu"); reject_sets(invalid);
  invalid = base_entry.at("backend_file_sets"); invalid["cuda"]["backends"] = json::array(); reject_sets(invalid);
  invalid = base_entry.at("backend_file_sets"); invalid["cuda"]["files"].push_back(cuda_files.front()); reject_sets(invalid);
  invalid = base_entry.at("backend_file_sets"); invalid.erase("cuda"); reject_sets(invalid);
  invalid = base_entry.at("backend_file_sets"); invalid["cuda"]["backends"] = {"metal"}; reject_sets(invalid);
  invalid = base_entry.at("backend_file_sets"); invalid["cuda"]["files"] = json::array(); reject_sets(invalid);
  invalid = base_entry.at("backend_file_sets"); invalid["cuda"]["files"] = cpu_files; reject_sets(invalid);
  invalid = base_entry.at("backend_file_sets"); invalid["cuda"]["filez"] = cuda_files; reject_sets(invalid);
}

int main(int argc, char** argv) {
  try {
    require(argc == 2 || argc == 6,
            "usage: mm_catalog_test CATALOG_DIR [MODEL PRECISION BACKEND FILES_DIR]");
    const auto catalog = mm::Catalog::load(argv[1]);
    if (argc == 6) {
      const auto& model = find(catalog, argv[2]);
      const auto precision = model.precisions.find(argv[3]);
      require(precision != model.precisions.end(), "missing precision " + std::string(argv[3]));
      std::cout << mm::runner_config(model, precision->second, argv[4], argv[5]).dump() << '\n';
      return 0;
    }

    test_voice_packs(find(catalog, "sano"));
    for (const auto* model : catalog.all()) {
      require(catalog.find(model->id) == model, "canonical lookup failed for " + model->id);
      for (const auto& alias : model->aliases) {
        require(catalog.find(alias) == model, "alias lookup failed for " + alias);
      }
      for (const auto& [role, input] : model->inputs.items()) {
        const auto types = input.value("types", json::array()).dump();
        require(types.find("png") == std::string::npos || types.find("jpeg") != std::string::npos,
                model->id + " refuses a photo as '" + role + "'");
      }
      // No engine takes 0 for these two, but Mithi's on the processor does: it is "always the likeliest word" there.
      for (const std::string above_zero : {"top_p", "repetition_penalty"})
        if (model->params.contains(above_zero))
          require(mm::validate_request(*model, {{above_zero, 0}}, nullptr, {}, nullptr, "cpu").empty() == (model->id == "mithi"),
                  model->id + " and a " + above_zero + " of 0");
    }
    require(!catalog.find("no-such-model"), "unknown model lookup succeeded");
    require(!find(catalog, "kokoro").precisions.contains("q8_0"),
            "Kokoro should omit Q8_0 until a revision-stamped pack is ready");
    const auto& omni = find(catalog, "omnivoice");
    require(!omni.params.contains("duration_sec"),
            "OmniVoice does not keep to a length, so it should not offer one");
    for (const char* id : {"omnivoice", "breeze"}) {
      const auto& model = find(catalog, id);
      const auto& seed = model.params.at("seed");
      const auto seed_error = [&](int64_t value) {
        return mm::validate_request(model, {{"seed", value}}, {{"text", "Hello."}}, "tts");
      };
      require(seed.flag == "--seed" && seed.server == "seed" && seed.def.is_null() &&
                  seed_error(0).empty() && seed_error(4294967295LL).empty() && !seed_error(-1).empty() &&
                  seed_error(4294967296LL).find("0-4294967295") != std::string::npos,
              model.id + " should accept an optional unsigned 32-bit seed");
      require(mm::render_show(model).find("0 to 4294967295") != std::string::npos,
              model.id + " should display the exact seed range");
    }
    const auto& turbo_clone = find(catalog, "chatterbox-turbo-clone");
    const auto& clone_seed = turbo_clone.params.at("seed");
    const auto clone_error = [&](int64_t value) {
      return mm::validate_request(turbo_clone, {{"seed", value}}, {{"text", "Hello."}, {"ref_audio", "me.wav"}}, "clone");
    };
    require(clone_seed.flag == "--seed" && clone_seed.server == "seed" && clone_seed.def.is_null() &&
                clone_error(0).empty() && clone_error(4294967295LL).empty() && !clone_error(-1).empty() &&
                !clone_error(4294967296LL).empty(),
            "Chatterbox Turbo Clone accepts an optional unsigned 32-bit seed");
    for (const char* id : {"chatterbox-turbo", "chatterbox-turbo-clone", "qwen3-tts-base", "qwen3-tts-base-1.7b",
                           "qwen3-tts-custom", "qwen3-tts-custom-1.7b"})
      for (const auto& [name, precision] : find(catalog, id).precisions)
        require(precision.server_config.contains("max_chunk_chars"),
                std::string(id) + " " + name + " reads a long text in one pass, which loses its end");
    require(find(catalog, "whisper-large-v3-turbo").id == "whisper-turbo",
            "Whisper artifact alias should resolve to the existing server ID");
    const auto& ltx = find(catalog, "ltx-2.5");
    require(ltx.id == "ltx-2.5-dev", "LTX alias should resolve to the existing server ID");
    require(mm::default_precision(ltx, "cuda") == "q8_0", "LTX CUDA default should be q8_0");
    require(mm::default_precision(ltx, "no-such-backend").empty(), "unknown backend has a default");

    const auto no_inputs = json::object();
    const auto task = ltx.tasks.front();
    const auto bounds = mm::validate_request(ltx, {{"frames", 9999}}, no_inputs, task);
    require(bounds.find("frames=9999") != std::string::npos && bounds.find("1-625") != std::string::npos,
            "expected an out-of-range message for frames, got: " + bounds);
    const auto bad_key = mm::validate_request(ltx, {{"unknown-test-key", true}}, no_inputs, task);
    require(bad_key.find("unknown-test-key") != std::string::npos && bad_key.find("frames") != std::string::npos,
            "expected bad and valid request keys in the error, got: " + bad_key);
    const auto bad_role = mm::validate_request(ltx, json::object(), {{"unknown-test-role", "input.wav"}}, task);
    require(bad_role.find("unknown-test-role") != std::string::npos && bad_role.find("prompt") != std::string::npos,
            "expected bad and valid input roles in the error, got: " + bad_role);
    const auto bad_task_input = mm::validate_request(ltx, json::object(), {{"image", "frame.png"}}, "t2v");
    require(bad_task_input.find("t2v") != std::string::npos && bad_task_input.find("i2v") != std::string::npos,
            "expected the requested and accepted tasks for the input, got: " + bad_task_input);
    require(!mm::validate_request(ltx, {{"frames", 10}}, no_inputs, task).empty(),
            "LTX accepted a frame count outside its step");
    require(!mm::validate_request(ltx, {{"size", "511x320"}}, no_inputs, task).empty(),
            "LTX accepted a width outside its step");
    require(mm::validate_request(ltx, {{"size", "512x320"}, {"frames", 25}}, no_inputs, task).empty(),
            "LTX rejected valid dimensions and frame count");
    for (const auto* model : catalog.all()) {  // H.264 holds 36,864 blocks of 16x16 pixels, in any shape
      if (model->kind != "video" || model->id == "wan2.1-t2v-1.3b" || model->id == "wan2.2-t2v-a14b")
        continue;  // Wan2.1 and Wan2.2 A14B take at most 1280 on a side
      const auto of_size = [&](const json& size) { return mm::validate_request(*model, size, no_inputs, "t2v"); };
      for (const char* size : {"4096x2304", "2304x4096", "3072x3072"})
        require(of_size({{"size", size}}).empty(), model->id + " refused " + size + ": " + of_size({{"size", size}}));
      for (const json& size : {json{{"size", "4096x4096"}}, json{{"width", 4096}, {"height", 4096}}})
        require(of_size(size) == "4096x4096 is too large for an H.264 video: at this width the largest size is 4096x2304",
                model->id + " took a picture that H.264 cannot hold: " + of_size(size));
      require(mm::video_size_error(*model, {{"size", "8192x8192"}}).empty(), model->id + " named a size that it does not take");
      require(of_size({{"size", "2560x4096"}}).ends_with(" 2560x3648") || of_size({{"size", "2560x4096"}}).ends_with(" 2560x3680"),
              model->id + ": " + of_size({{"size", "2560x4096"}}));
    }
    require(!mm::validate_request(ltx, {}, no_inputs, "flf2v").empty(),
            "LTX accepted first/last frame generation without references");
    require(mm::validate_request(ltx, {}, {{"image", "frame.png"}, {"end_image", "last.png"}}, "flf2v").empty(),
            "LTX rejected a first/last frame request");
    require(mm::validate_request(ltx, {{"size", "768x448"}, {"frames", 121}, {"fps", 24}, {"steps", 20},
                                      {"seed", 7}, {"guidance", 3.0}, {"strength", 0.5}, {"negative", "blurry"}},
                                 no_inputs, "t2v").empty(),
            "LTX rejected the documented video parameters");
    require(mm::validate_request(ltx, {}, {{"audio", "beat.wav"}}, "a2v").empty(),
            "LTX rejected the documented audio-guided generation request");
    require(mm::validate_request(ltx, {{"flow_shift", 2.0}}, no_inputs, "t2v").find("planned") !=
                std::string::npos,
            "LTX should report that flow shift control is planned");
    require(mm::param_name(ltx, "num_frames") == "frames" && mm::param_name(ltx, "guidance_scale") == "guidance" &&
                mm::param_name(ltx, "frames") == "frames" && mm::param_name(ltx, "sigma") == "sigma",
            "API names should lead to the catalog's names");
    const auto media_error = [&](std::string_view id, const json& params) {
      const auto& model = find(catalog, id);
      return mm::validate_request(model, params, no_inputs, model.tasks.front());
    };
    for (const auto* id : {"wan2.2-ti2v-5b", "wan2.1-t2v-1.3b", "wan2.2-t2v-a14b", "ltx-2.5", "ltx-2.5-distilled", "qwen-image-2.1", "flux", "minimax-h3-image"}) {
      require(media_error(id, {{"seed", -1}, {"size", "512x320"}}).empty(), std::string(id) + " refused a random seed or a size");
      require(!media_error(id, {{"seed", -2}}).empty(), std::string(id) + " accepted seed -2");
      const bool image = find(catalog, id).kind == "image";
      require(media_error(id, {{"size", "auto"}}).empty() == image, std::string(id) + " has the wrong answer to size auto");
    }
    for (const auto& [id, params] : std::initializer_list<std::pair<const char*, json>>{
             {"wan2.2-ti2v-5b", {{"frames", 10}}}, {"wan2.2-ti2v-5b", {{"width", 500}}}, {"wan2.2-ti2v-5b", {{"size", "512x300"}}},
             {"wan2.2-ti2v-5b", {{"guidance_scale", 0}}}, {"wan2.2-ti2v-5b", {{"flow_shift", 0}}},
             {"wan2.1-t2v-1.3b", {{"frames", 10}}}, {"wan2.1-t2v-1.3b", {{"width", 500}}},
             {"wan2.1-t2v-1.3b", {{"width", 16}}}, {"wan2.1-t2v-1.3b", {{"height", 16}}},
             {"wan2.1-t2v-1.3b", {{"size", "16x32"}}}, {"wan2.1-t2v-1.3b", {{"size", "32x16"}}},
             {"wan2.2-t2v-a14b", {{"boundary_ratio", 1.5}}}, {"wan2.2-t2v-a14b", {{"guidance_scale_2", 0}}},
             {"ltx-2.5", {{"strength", 1.5}}}, {"ltx-2.5-distilled", {{"strength", -0.1}}},
             {"qwen-image-2.1", {{"size", "520x512"}}}, {"qwen-image-2.1", {{"guidance_scale", 0}}}, {"flux", {{"height", 520}}}})
      require(!media_error(id, params).empty(), std::string(id) + " accepted " + params.dump());
    require(media_error("wan2.1-t2v-1.3b", {{"width", 32}, {"height", 32}}).empty() &&
                media_error("wan2.1-t2v-1.3b", {{"size", "32x32"}}).empty(),
            "Wan2.1 refused the minimum clip size");
    require(media_error("wan2.2-ti2v-5b", {{"frames", 121}, {"size", "1280x704"}}).empty(), "Wan refused the publisher's size");
    const auto& whisper = find(catalog, "whisper-turbo");
    require(mm::validate_request(whisper, {{"diarizer", "nemotron-3-diarization:q8_0"}}, {{"audio", "me.wav"}}, "").empty() &&
                !mm::validate_request(whisper, {{"diarizer", "wespeaker:q8_0"}}, {{"audio", "me.wav"}}, "").empty(),
            "the speaker model's precision can follow its name");
    require(mm::render_show(find(catalog, "whisper")).find("--set weights=FILE") != std::string::npos &&
                mm::render_show(find(catalog, "tts-1")).find("--set weights=FILE") != std::string::npos &&
                mm::render_show(find(catalog, "kokoro")).find("FILE.sha256") != std::string::npos &&
                mm::render_show(omni).find("--set weights=FILE") == std::string::npos,
            "show should list the local weights option for Whisper Turbo and Kokoro");
    for (const auto* model : catalog.all())  // classifiers and diarizers do not transcribe words
      require((model->kind == "transcription" && model->id != "ast-audioset" && model->id != "nemotron-3-diarization" &&
               model->id != "qwen3-forced-aligner" &&
               model->features.value("turn_detection", "") != "now" &&
               model->id != "pyannote-community-1") ==
                  model->params.contains("vad"),
              model->id + " has the wrong answer to vad");
    // No default: only an unset flash_attention may pick flash attention per request, so false must reach the runner.
    require(mm::load_options(whisper, {{"flash_attention", false}}).dump() == R"({"flash_attention":false})" &&
                whisper.params.at("flash_attention").def.is_null(),
            "Whisper lost an explicit flash_attention=false, or gave it a default");
    require(mm::validate_request(whisper, {{"timestamps", "word"}},
                                 {{"audio", {{"filename", "audio.WAV"}}}}, "transcribe").empty(),
            "Whisper rejected the documented word timestamps request");
    require(!mm::validate_request(whisper, {{"timestamps", "sentence"}},
                                  {{"audio", "audio.wav"}}, "transcribe").empty(),
            "Whisper accepted an unsupported timestamp granularity");
    require(mm::validate_request(whisper, {{"language", "fr"}}, {{"audio", "talk.wav"}}, "translate").empty(),
            "Whisper rejected the documented translation request");
    require(whisper.features.value("translation", "") != "now", "the page would offer a translation that turbo does not make");
    require(mm::validate_request(whisper, {}, {{"mic", "default"}}, "transcribe").find("planned") !=
                std::string::npos,
            "Whisper should report that live microphone input is planned");
    require(mm::unknown_tags(whisper, "[happy]").empty(), "a model without a tag list named an unknown tag");
    const auto path = std::filesystem::absolute("release with spaces");
    const auto& ltx_fast = find(catalog, "ltx-2.5-distilled");
    for (const auto& [tag, precision] : ltx_fast.precisions) {
      const auto entry = mm::runner_config(ltx_fast, precision, "cuda", path).at("models").at(0);
      require(entry.at("options").at("distilled") == true && entry.at("assets").contains("latent_upscaler") &&
                  entry.at("assets").at("diffusion").get<std::string>().find("distilled") != std::string::npos,
              "the distilled LTX entry must run the distilled weights with their own steps and upscaler: " + tag);
    }
    require(!ltx_fast.params.contains("steps") && !ltx_fast.params.contains("guidance"),
            "the distilled LTX model has fixed steps and no guidance");
    require(mm::validate_request(ltx_fast, {}, {{"image", "frame.png"}, {"end_image", "last.png"}}, "flf2v").empty() &&
                mm::validate_request(ltx_fast, {}, {{"end_image", "last.png"}}, "e2v").empty(),
            "the distilled LTX model rejected a last-frame request");
    require(mm::validate_request(ltx_fast, {{"audio_start_time", 0.25}}, {{"audio", "beat.wav"}}, "a2v").empty() &&
                mm::validate_request(ltx_fast, {}, {{"audio", "beat.wav"}, {"image", "frame.png"}}, "a2v").empty(),
            "the distilled LTX model rejected an audio-guided request");
    const auto& ltx_q4 = ltx.precisions.at("q4_k");
    require(mm::default_precision(ltx, "metal") == "q4_k", "LTX Metal should default to Q4_K");
    for (const auto& [tag, precision] : ltx.precisions) {
      const auto has_metal = std::find(precision.backends.begin(), precision.backends.end(), "metal") !=
                             precision.backends.end();
      require(has_metal == (tag == "q4_k"), "only LTX Q4_K should support Metal");
    }
    const auto tokenizer = (path / "LTX-2.5-GGUF/ltx-2.5-tokenizer.json").lexically_normal().string();
    const std::map<std::string, std::string> common_env{{"ED_LTX_GEMMA_TOKENIZER", tokenizer}};
    auto metal_env = common_env;
    metal_env.insert({
        {"ED_MAPPED_SCRATCH", "0"},
        {"ED_NO_UMA_SHORTCIRCUIT", "1"},
        {"ED_ASYNC_OFFLOAD", "0"},
        {"ED_LTX_PREPARE_CONTEXT", "1"},
        {"ED_LTX_RESIDENT_CONNECTORS_ONLY", "1"},
    });
    require(mm::runner_environment(ltx_q4, "metal", path) == metal_env,
            "LTX Metal runner environment should include the tokenizer and paired context settings");
    const auto& ltx_q8 = ltx.precisions.at("q8_0");
    const auto& ltx_bf16 = ltx.precisions.at("bf16");
    auto cuda_env = common_env;
    cuda_env.insert({
        {"ED_LTX_PREPARE_CONTEXT", "1"},
        {"ED_LTX_RESIDENT_DENOISE_ONLY", "1"},
        {"ED_LTX_RESIDENT_CONNECTORS_ONLY", "1"},
        {"ED_LTX_COMPACT_MODULATION", "1"},
        {"ED_LTX_FUSED_DIT", "auto"},
    });
    require(mm::runner_environment(ltx_q4, "cuda", path) == cuda_env,
            "LTX CUDA runner environment should keep the denoiser on the GPU between steps and use the fused one");
    cuda_env.insert({"ED_LTX_KEEP_LOADED", "1"});
    for (const auto* tag : {"q8_0", "bf16"})
      require(mm::runner_environment(ltx.precisions.at(tag), "cuda", path) == cuda_env,
              "LTX Q8_0 and BF16 should also keep every part loaded on a card that can hold them");
#ifndef _WIN32
    setenv("ED_LTX_FUSED_DIT", "0", 1);
    require(mm::runner_environment(ltx_q8, "cuda", path).at("ED_LTX_FUSED_DIT") == "0",
            "a variable that the user has set should win over the catalog's");
    unsetenv("ED_LTX_FUSED_DIT");
#endif
    require(mm::runner_environment(ltx_q8, "cpu", path) == common_env,
            "LTX CPU runner environment should include only the tokenizer");
    auto rocm_env = common_env;
    rocm_env.insert({
        {"ED_LTX_PREPARE_CONTEXT", "1"},
        {"ED_LTX_RESIDENT_CONNECTORS_ONLY", "1"},
        {"ED_LTX_RESIDENT_DENOISE_ONLY", "1"},
        {"ED_LTX_COMPACT_MODULATION", "1"},
        {"ED_HIP_FA_MMA", "1"},
    });
    require(mm::runner_environment(ltx_bf16, "rocm", path) == rocm_env,
            "LTX ROCm runner environment should prepare the prompt once and use matrix-core attention");
    // Not "auto", which is off under WSL2: that is how Radeon cards run on Windows.
    rocm_env.insert({"ED_LTX_FUSED_DIT", "1"});
    for (const auto* tag : {"q4_k", "q8_0"})
      require(mm::runner_environment(ltx.precisions.at(tag), "rocm", path) == rocm_env,
              "LTX ROCm runner environment should use the fused denoiser for Q8_0 and Q4_K");
    const json cuda_bf16_options{{"threads", 4}, {"max_vram_gb", 1000}, {"dit_offload", true},
                                 {"vae_offload", true}, {"mapped_weights", true}};
    require(mm::runner_config(ltx, ltx_bf16, "cuda", path).at("models").at(0).at("options") == cuda_bf16_options,
            "LTX CUDA BF16 should budget all free VRAM, not a fixed 23.3 GB");
    require(mm::memory_gb(ltx_bf16, "cuda") == 37.8193359375, "LTX CUDA BF16 memory should be the measured peak");
    require(mm::memory_gb(ltx_q4, "cuda") == 13.63 && mm::minimum_memory_gb(ltx_q4, "cuda") == 6.75,
            "LTX Q4_K streams on CUDA, so it runs with less free memory than its peak");
    require(mm::minimum_memory_gb(ltx_bf16, "cuda") == mm::memory_gb(ltx_bf16, "cuda"), "without a minimum the peak counts");
    const json metal_options{{"threads", 6}, {"max_vram_gb", 6.0}, {"dit_offload", true},
                             {"vae_offload", true}, {"text_encoder_offload", true},
                             {"mapped_weights", true}, {"dit_segment_mb", 600}};
    require(mm::runner_config(ltx, ltx_q4, "metal", path).at("models").at(0).at("options") == metal_options,
            "LTX Metal runner options should match the verified preset");
    for (const auto* backend : {"cuda", "rocm", "cpu", "metal"}) {
      const bool slow = std::string_view(backend) == "cpu" || std::string_view(backend) == "metal";
      const int frames = slow ? 9 : 49, steps = slow ? 6 : 20;
      require(mm::param_default(ltx.params.at("frames"), backend) == frames &&
                  mm::param_default(ltx.params.at("steps"), backend) == steps,
              "LTX should default to a short test clip on CPU and Metal only");
      const auto defaults = mm::runner_config(ltx, ltx_q4, backend, path).at("models").at(0).at("defaults");
      require(defaults.value("num_frames", 49) == frames && defaults.value("steps", 20) == steps &&
                  defaults.contains("negative_prompt"),
              "the LTX server defaults should match the command line's");
    }
    const auto& wan = find(catalog, "wan2.2-ti2v-5b");
    for (const auto& [tag, precision] : wan.precisions)
      for (const auto& backend : precision.backends) {
        const bool slow = backend == "cpu" || backend == "metal";
        const auto defaults = mm::runner_config(wan, precision, backend, path).at("models").at(0).at("defaults");
        for (const auto& [name, value] : std::map<std::string, int>{
                 {"width", 768}, {"height", 448}, {"frames", slow ? 25 : 49},  // shorter clips are often noise
                 {"steps", 20}, {"guidance_scale", 5}, {"flow_shift", 5}})
          require(mm::param_default(wan.params.at(name), backend) == value &&
                      defaults.at(name == "frames" ? "num_frames" : name) == value,
                  "Wan " + tag + " on " + backend + " should default to a watchable clip: " + name);
      }
    const auto& small = find(catalog, "wan2.1-t2v-1.3b");
    for (const auto& [tag, precision] : small.precisions)
      for (const auto& backend : precision.backends) {
        const bool slow = backend == "cpu" || backend == "metal";
        const auto defaults = mm::runner_config(small, precision, backend, path).at("models").at(0).at("defaults");
        for (const auto& [name, value] : std::map<std::string, int>{
                 {"width", 832}, {"height", 480}, {"frames", backend == "cpu" ? 17 : slow ? 33 : 81},
                 {"steps", 50}, {"guidance_scale", 5}, {"flow_shift", 3}})
          require(mm::param_default(small.params.at(name), backend) == value &&
                      defaults.at(name == "frames" ? "num_frames" : name) == value,
                  "Wan2.1 " + tag + " on " + backend + " should default to the publisher's clip: " + name);
      }
    {
      // An Android phone starts smaller and shorter, from the command line and from `serve`, with 4-bit weights.
      mm::override_cpu_platform("android-arm64");
      const auto there = mm::Catalog::load(argv[1]);
      const auto& phone = find(there, "wan2.1-t2v-1.3b");
      require(mm::default_precision(phone, "cpu") == "q4_k" && mm::default_precision(small, "cpu") == "mixed",
              "Wan2.1 should default to 4-bit weights on an Android phone only");
      for (const auto& [tag, precision] : phone.precisions) {
        const auto defaults = mm::runner_config(phone, precision, "cpu", path).at("models").at(0).at("defaults");
        for (const auto& [name, value] :
             std::map<std::string, int>{{"width", 416}, {"height", 240}, {"frames", 17}, {"steps", 10}})
          require(mm::param_default(phone.params.at(name), "cpu") == value &&
                      defaults.at(name == "frames" ? "num_frames" : name) == value,
                  "Wan2.1 " + tag + " on a phone should default to the short clip: " + name);
      }
      mm::override_cpu_platform("");
    }
    const auto& experts = find(catalog, "wan2.2-t2v-a14b");
    for (const auto& [tag, precision] : experts.precisions)
      for (const auto& backend : precision.backends) {
        const auto config = mm::runner_config(experts, precision, backend, path).at("models").at(0);
        const auto defaults = config.at("defaults");
        require(config.at("assets").contains("diffusion") && config.at("assets").contains("diffusion_low_noise"),
                "Wan2.2 A14B " + tag + " needs both transformers");
        for (const auto& [name, value] : std::map<std::string, double>{
                 {"steps", 40}, {"guidance_scale", 4}, {"guidance_scale_2", 3}, {"boundary_ratio", 0.875},
                 {"flow_shift", 12}})
          require(defaults.at(name) == value && experts.params.at(name).def == value,
                  "Wan2.2 A14B " + tag + " should default to the publisher's " + name);
      }
    require(ltx_q4.memory_by_backend.at("metal").source == "measured" &&
                mm::format_memory_gb(mm::memory_gb(ltx_q4, "metal")) == "7.7 GB",
            "LTX Metal should show a measured 7.7 GB process footprint");

    {
      json gpu_config{{"engines", {{"default", {{"device", 0}}}}},
                      {"models", json::array({{{"options", {{"device", "CUDA0"}}}}})}};
      mm::select_gpu(gpu_config, "cuda", 1);
      require(gpu_config["engines"]["default"]["device"] == 1 && gpu_config["models"][0]["options"]["device"] == "CUDA1",
              "--device cuda:1 should reach both the engine entry and the model's device option");
      json rocm_config{{"models", json::array({{{"options", {{"device", "ROCm0"}}}}})}};
      mm::select_gpu(rocm_config, "rocm", 2);
      require(!rocm_config.contains("engines") && rocm_config["models"][0]["options"]["device"] == "ROCm2",
              "--device rocm:2 should reach an image runner's device option");
      json plain_config{{"models", json::array({{{"options", {{"threads", 2}}}}, {{"backend", "x"}}})}};
      mm::select_gpu(plain_config, "cuda", 1);
      require(plain_config["models"][0]["options"].size() == 1 && !plain_config["models"][1].contains("options"),
              "select_gpu must not add a device key to runners that have none (B30)");
    }
    for (const auto* model_ptr : catalog.all()) {
      const auto& model = *model_ptr;
      for (const auto& [tag, precision] : model.precisions) {
        for (const auto backend : {"cuda", "rocm"}) {
          if (std::find(precision.backends.begin(), precision.backends.end(), backend) == precision.backends.end())
            continue;
          auto config = mm::runner_config(model, precision, backend, path);
          const auto before = config["models"];
          mm::select_gpu(config, backend, 0);
          require(config["models"] == before,
                  model.id + ":" + tag + " " + backend + " model options should be unchanged on GPU 0 (B30)");
        }
      }
    }
    require(mm::load_options(find(catalog, "minimax-h3-image"), {{"pack_weights", "on"}, {"seed", 3}}) == json({{"pack_weights", "on"}}) &&
                mm::load_options(find(catalog, "minimax-h3-image"), {{"seed", 3}}).empty() && mm::load_options(whisper, nullptr).empty(),
            "only the settings that the catalog marks go into the runner's options");
    const auto& qwen_image = find(catalog, "qwen-image-2.1");
    // Quantized Qwen Image: BF16 stays the default on CUDA and ROCm, and a card without room for all blocks streams some.
    for (const char* tag : {"q8_0", "q4_k"}) {
      const auto& precision = qwen_image.precisions.at(tag);
      require(precision.backends == std::vector<std::string>{"cpu", "cuda", "rocm", "metal"}, "Qwen Image Q8_0 and Q4_K run on every backend");
      for (const char* backend : {"cuda", "rocm"})
        require(mm::runner_config(qwen_image, precision, backend, path).at("models").at(0).at("options").at("offload") == "auto",
                "quantized Qwen Image streams what does not fit");
    }
    require(mm::default_precision(qwen_image, "cuda") == "bf16" && mm::default_precision(qwen_image, "rocm") == "bf16",
            "Qwen Image should default to BF16 on CUDA and ROCm");
    require(mm::default_precision(qwen_image, "metal") == "q8_0", "Qwen Image should default to Q8_0 on Metal");
    // Only Linux x86-64 CPUs use these thread limits. Elsewhere the runner chooses.
    for (const auto* id : {"cohere-transcribe-2.0", "cohere-transcribe-2.0-nano", "omnivoice"}) {
      const auto& model = find(catalog, id);
      const int limit = model.id == "omnivoice" ? 20 : 8;
      for (const auto& [tag, precision] : model.precisions) {
        const auto config = [&](const char* platform, unsigned cpus, const char* backend) {
          mm::set_target_platform(platform, cpus);
          auto entry = mm::runner_config(model, precision, backend, path).at("models").at(0);
          mm::set_target_platform("", 0);
          return entry;
        };
        require(config("linux-x86_64", 4, "cpu").at("options").at("threads") == 4 &&
                    config("linux-x86_64", 64, "cpu").at("options").at("threads") == limit,
                model.id + " should use one thread per core up to its limit");
        require(!config("linux-x86_64", 20, "cuda").contains("options") &&
                    !config("linux-arm64", 20, "cpu").contains("options"),
                "only the Linux x86-64 CPU should get a thread count");
        auto entry = config("linux-x86_64", 20, "cpu");
        mm::set_threads(entry, 3);
        require(entry.at("options").at("threads") == 3, "--threads should win over the catalog");
      }
    }
    // KittenTTS on a Linux x86-64 CPU: one thread per physical core, at most 4 (the runner alone takes 2).
    for (const auto* id : {"kitten-tts-2-mini", "kitten-tts-2-nano", "kitten-tts-2-pico", "kitten-tts-mini-0.8",
                           "kitten-tts-micro-0.8", "kitten-tts-nano-0.8"}) {
      const auto& kitten = find(catalog, id);
      for (const auto& [tag, precision] : kitten.precisions) {
        const auto config = [&](const char* platform, unsigned cpus, const char* backend, unsigned cores = 0) {
          mm::set_target_platform(platform, cpus, 0, cores);
          auto entry = mm::runner_config(kitten, precision, backend, path).at("models").at(0);
          mm::set_target_platform("", 0);
          return entry;
        };
        require(config("linux-x86_64", 20, "cpu").at("options").at("threads") == 4 &&
                    config("linux-x86_64", 2, "cpu").at("options").at("threads") == 2 &&
                    config("linux-x86_64", 4, "cpu", 2).at("options").at("threads") == 2 &&
                    config("linux-x86_64", 6, "cpu", 3).at("options").at("threads") == 3,
                "KittenTTS should use one thread per physical core, from 2 to 4");
        require(!config("linux-arm64", 20, "cpu").at("options").contains("threads") &&
                    !config("linux-x86_64", 20, "cuda").at("options").contains("threads"),
                "only the Linux x86-64 CPU should get a KittenTTS thread count");
      }
    }
    {
      const auto& model = find(catalog, "kitten-tts-2-gguf");
      const auto& ternary = model.precisions.at("ternary");
      const auto& q8 = model.precisions.at("q8_0");
      const auto accepts = [&](const mm::Precision& pack, const std::string& name) {
        return mm::validate_request(model, {{"voice", name}}, {{"text", "Hello."}}, "tts", &pack).empty();
      };
      const std::set<std::string> names(ternary.voices.begin(), ternary.voices.end());
      require(names.size() == 115 && names.size() == ternary.voices.size() && names.contains("AirportAnnouncer") &&
                  names.contains("Willow") && model.params.at("voice").def == "Bruno",
              "KittenTTS 2 ternary should offer its 115 public presets and default to Bruno");
      for (const auto& name : names)
        require(accepts(ternary, name) && accepts(q8, name), "both KittenTTS 2 precisions should offer " + name);
      for (const auto* name : {"LittleGirlExplaining", "SchoolboyPresentation", "SpanishChildCuento", "PreparedBruno"})
        require(!accepts(ternary, name) && !accepts(q8, name), std::string("KittenTTS 2 should refuse ") + name);
      require(!accepts(ternary, "unlisted") && !accepts(q8, "unlisted") &&
                  mm::render_show(model).find("\nVOICES (q8_0, ternary): 115\nAirportAnnouncer, ") != std::string::npos,
              "KittenTTS 2 should list its voices once, with their number, and refuse unknown ones");
      require(mm::render_show(model).find("wav, 1 to 30 s, q8_0 only") != std::string::npos,
              "KittenTTS 2 should say which recordings it copies, and with which precision");
      const auto refusal = [&](const mm::Precision& pack, const std::string& name) {
        return mm::validate_request(model, {{"voice", name}}, {{"text", "Hello."}}, "tts", &pack);
      };
      require(refusal(q8, "Wilow").find(". Closest of 115 voices: Willow, ") != std::string::npos &&
                  refusal(ternary, "chinesenews").find("voices: ChineseNewsCctv, ") != std::string::npos &&
                  refusal(q8, "Wilow").find("Alfred") == std::string::npos,
              "a mistyped voice should get the closest names, not all 115");
      json lowercase_voice = {{"voice", "willow"}};
      mm::use_listed_voice(model, lowercase_voice, &q8);
      require(lowercase_voice.at("voice") == "Willow" &&
                  mm::validate_request(model, lowercase_voice, {{"text", "Hello."}}, "tts", &q8).empty(),
              "KittenTTS 2 should accept a voice name in any case and keep its listed spelling");
      auto only = q8;
      only.voices = {"Bruno"};
      require(refusal(only, "Willow").ends_with(". The q8_0 precision has it"),
              "a voice of another precision should name that precision");
    }
    // KittenTTS 2 GGUF on a Linux x86-64 CPU: the same count as the compact KittenTTS models above.
    {
      const auto& gguf = find(catalog, "kitten-tts-2-gguf");
      const auto config = [&](const char* platform, unsigned cpus, unsigned quota = 0, unsigned cores = 0,
                              const char* backend = "cpu") {
        mm::set_target_platform(platform, cpus, quota, cores);
        auto entry = mm::runner_config(gguf, gguf.precisions.at("q8_0"), backend, path).at("models").at(0);
        mm::set_target_platform("", 0);
        return entry;
      };
      require(config("linux-x86_64", 20).at("options").at("threads") == 4 &&
                  config("linux-x86_64", 6, 0, 3).at("options").at("threads") == 3 &&
                  config("linux-x86_64", 4, 0, 2).at("options").at("threads") == 2,
              "KittenTTS 2 GGUF should use one thread per physical core, from 2 to 4");
      // A quota of 1.5 or 1.9 CPUs reads as one whole CPU.
      require(config("linux-x86_64", 8, 1).at("options").at("threads") == 2 &&
                  config("linux-x86_64", 1).at("options").at("threads") == 1,
              "KittenTTS 2 GGUF should keep two threads under a small CPU quota");
      require(!config("linux-arm64", 20).contains("options") &&
                  !config("linux-x86_64", 20, 0, 0, "cuda").contains("options"),
              "only the Linux x86-64 CPU should get a KittenTTS 2 GGUF thread count");
      auto entry = config("linux-x86_64", 20);
      mm::set_threads(entry, 3);
      require(entry.at("options").at("threads") == 3, "--threads should win over the KittenTTS 2 GGUF default");
    }
    // Nemotron F16 and BF16 take 32 requests at once only on the cards where a batch gave each the words it gets alone.
    const auto& nemotron = find(catalog, "nemotron-3.5-asr-streaming");
    for (const char* tag : {"f16", "bf16"}) {
      for (const auto& [backend, card, batched] : {std::tuple{"cuda", "8.9", true}, {"cuda", "8.6", false},
                                                   {"cuda", "7.5", false}, {"cuda", "", false}, {"rocm", "gfx1100", true},
                                                   {"rocm", "gfx1201", false}, {"rocm", "gfx1030", false}}) {
        const auto entry =
            mm::runner_config(nemotron, nemotron.precisions.at(tag), backend, path, card).at("models").at(0);
        require(!entry.contains("$card") && entry.value("max_inflight", 1) == (batched ? 32 : 1) &&
                    entry.value("options", json::object()).value("exact_batches", false) == batched,
                "Nemotron 16-bit should batch on measured cards only");
      }
    }
#if defined(__linux__)
    // Kokoro's threads finish within one time slice, so a CPU quota does not cut their count.
    {
      const auto& kokoro = find(catalog, "kokoro");
      mm::set_target_platform("", 32, 4);
      const auto entry = mm::runner_config(kokoro, kokoro.precisions.at("f32"), "cpu", path).at("models").at(0);
      mm::set_target_platform("", 0);
      require(entry.at("options").at("threads") == 8 && entry.at("options").at("instances") == 4,
              "Kokoro should keep its thread count under a CPU quota");
    }
#endif
    // Drama on a Linux x86-64 CPU: one thread per physical core, at most 4, and two under a small CPU quota.
    {
      const auto& drama = find(catalog, "drama");
      const auto& drama_seed = drama.params.at("seed");
      require(drama_seed.flag == "--seed" && drama_seed.server == "seed" && drama_seed.def.is_null() &&
                  mm::validate_request(drama, {{"seed", 0}}, {{"text", "Hello."}}, "tts").empty() &&
                  mm::validate_request(drama, {{"seed", 4294967295LL}}, {{"text", "Hello."}, {"ref_audio", "me.wav"}}, "clone").empty() &&
                  !mm::validate_request(drama, {{"seed", -1}}, {{"text", "Hello."}}, "tts").empty() &&
                  !mm::validate_request(drama, {{"seed", 4294967296LL}}, {{"text", "Hello."}}, "tts").empty(),
              "Drama3 accepts an optional unsigned 32-bit seed");
      const auto config = [&](const char* platform, unsigned cpus, unsigned quota = 0, const char* backend = "cpu",
                              unsigned cores = 0) {
        mm::set_target_platform(platform, cpus, quota, cores);
        auto entry = mm::runner_config(drama, drama.precisions.at("iq3_xxs"), backend, path).at("models").at(0);
        mm::set_target_platform("", 0);
        return entry;
      };
      require(config("linux-x86_64", 2).at("options").at("threads") == 2 &&
                  config("linux-x86_64", 20).at("options").at("threads") == 4,
              "Drama should use one thread per CPU, at most 4");
      require(config("linux-x86_64", 4, 0, "cpu", 2).at("options").at("threads") == 2 &&
                  config("linux-x86_64", 6, 0, "cpu", 3).at("options").at("threads") == 3,
              "Drama should count physical cores, not hardware threads");
      // A quota of 1.5 or 1.9 CPUs reads as one whole CPU.
      require(config("linux-x86_64", 8, 1).at("options").at("threads") == 2 &&
                  config("linux-x86_64", 8, 3).at("options").at("threads") == 3 &&
                  config("linux-x86_64", 1).at("options").at("threads") == 1,
              "Drama should keep two threads under a small CPU quota");
      require(!config("linux-arm64", 20).contains("options"), "only Linux x86-64 should get a Drama CPU thread count");
      // On CUDA the experts of at least four layers still run on the CPU.
      require(config("linux-x86_64", 20, 0, "cuda").at("options").at("threads") == 8 &&
                  config("linux-x86_64", 20, 0, "cuda", 2).at("options").at("threads") == 2 &&
                  !config("linux-x86_64", 20, 0, "rocm").contains("options") &&
                  !config("linux-x86_64", 20, 0, "metal").contains("options"),
              "Drama on CUDA should use one thread per CPU core, at most 8");
      require(drama.params.at("cpu_expert_layers").load, "a user cannot set where Drama's experts run");
    }
#if defined(__linux__)
    // One thread per CPU core on Linux; accelerators keep four host threads.
    mm::set_target_platform("", 20);
    const auto image_threads = [&](const char* tag, const char* backend) {
      return mm::runner_config(qwen_image, qwen_image.precisions.at(tag), backend, path)
          .at("models").at(0).at("options").at("threads").get<int>();
    };
    for (const auto* tag : {"bf16", "f16", "f32", "q8_0", "q4_k"})
      require(image_threads(tag, "cpu") == 20, "Qwen Image should use every CPU core on Linux");
    require(image_threads("bf16", "cuda") == 4, "Qwen Image should keep four host threads on CUDA");
    const auto& h3 = find(catalog, "minimax-h3-image");
    for (const auto* tag : {"bf16", "f16", "f32", "q8_0", "q4_k"}) {
      auto entry = mm::runner_config(h3, h3.precisions.at(tag), "cpu", path).at("models").at(0);
      require(entry.at("options").at("threads") == 20, "MiniMax-H3 should use every CPU core on Linux");
      mm::set_threads(entry, 3);
      require(entry.at("options").at("threads") == 3, "--threads should win over the catalog");
      require(!mm::runner_config(h3, h3.precisions.at(tag), "cuda", path).at("models").at(0).at("options").contains("threads"),
              "MiniMax-H3 on CUDA should keep the runner's own thread count");
      require(mm::runner_config(h3, h3.precisions.at(tag), "rocm", path).at("models").at(0).at("options").at("offload") == "auto",
              "MiniMax-H3 on AMD GPUs should stream the layers that do not fit");
      require(h3.precisions.at(tag).memory_by_backend.contains("rocm"),
              "serve should not budget MiniMax-H3 on AMD GPUs as an unmeasured runner");
    }
    mm::set_target_platform("", 0);
#endif
    {
      const auto system_root = std::filesystem::absolute("cgroup-test");
      const auto write_groups = [&](const std::map<std::string, std::string>& files) {
        std::filesystem::remove_all(system_root);
        for (const auto& [name, text] : files) {
          std::filesystem::create_directories((system_root / name).parent_path());
          std::ofstream(system_root / name) << text << '\n';
        }
      };
      const std::string self = "proc/self/cgroup", v2 = "sys/fs/cgroup/";
#if defined(__linux__)  // only Linux has control groups: elsewhere the count is left as it is
      const auto cpus_with = [&](const std::map<std::string, std::string>& files) {
        write_groups(files);
        return vc::platform::cpus_within_quota(64, system_root);
      };
      const std::string v1 = "sys/fs/cgroup/cpu/";
      require(cpus_with({}) == 64, "no control groups means no CPU limit");
      require(cpus_with({{self, "0::/"}, {v2 + "cpu.max", "max 100000"}}) == 64, "max is not a CPU limit");
      require(cpus_with({{self, "0::/"}, {v2 + "cpu.max", "400000 100000"}}) == 4, "a container's CPU limit is ignored");
      require(cpus_with({{v2 + "cpu.max", "50000 100000"}}) == 1, "half a CPU should give one thread");
      require(cpus_with({{v2 + "cpu.max", "150000 100000"}}) == 2 && cpus_with({{v2 + "cpu.max", "765000 100000"}}) == 8,
              "part of a CPU should count as one");
      write_groups({{v2 + "cpu.max", "19200000 100000"}});
      require(vc::platform::cpus_within_quota(384, system_root) == 192, "a CPU limit above 128 should stay whole");
      require(cpus_with({{self, "0::/a.slice/b.service"}, {v2 + "a.slice/b.service/cpu.max", "800000 100000"},
                         {v2 + "a.slice/cpu.max", "600000 100000"}}) == 6, "a service's CPU limit is ignored");
      require(cpus_with({{self, "5:cpuset:/a\n4:cpu,cpuacct:/a\n0::/a"}, {v1 + "a/cpu.cfs_quota_us", "300000"},
                         {v1 + "a/cpu.cfs_period_us", "100000"}}) == 3, "a cgroup v1 CPU limit is ignored");
      require(cpus_with({{self, "5:cpuset:/a\n4:cpuacct,cpu:/docker/x"}, {v1 + "cpu.cfs_quota_us", "200000"},
                         {v1 + "cpu.cfs_period_us", "100000"}}) == 2, "a cgroup v1 container's CPU limit is ignored");
      require(cpus_with({{self, "5:cpuset:/a"}, {v1 + "a/cpu.cfs_quota_us", "300000"},
                         {v1 + "a/cpu.cfs_period_us", "100000"}}) == 64, "a cpuset group is not a CPU limit");
      require(cpus_with({{self, "4:cpuacct,cpu:/docker/x"}, {v1 + "cpu.cfs_quota_us", "-1"},
                         {v1 + "cpu.cfs_period_us", "100000"}}) == 64, "a cgroup v1 quota of -1 is not a limit");
#endif
      const auto ram_with = [&](const std::map<std::string, std::string>& files, std::uint64_t ram = 16384) {
        write_groups(files);
        return mm::cgroup_ram(ram, system_root);
      };
      const std::string memory_v1 = "sys/fs/cgroup/memory/";
      require(ram_with({{self, "0::/a.slice/b.service"}, {v2 + "a.slice/b.service/memory.max", "8192"},
                        {v2 + "a.slice/memory.max", "4096"}, {v2 + "memory.max", "max"}}) == 4096,
              "a nested v2 memory limit must also respect its ancestors");
      require(ram_with({{self, "0::/a/b"}, {v2 + "a/b/memory.max", "2048"},
                        {v2 + "a/memory.max", "4096"}, {v2 + "memory.max", "8192"}}) == 2048,
              "a tighter v2 leaf limit must count");
      require(ram_with({{self, "0::/docker/hidden"}, {v2 + "memory.max", "4096"}}, 0) == 4096,
              "a mount-root limit can supply the budget when physical RAM is unknown");
      require(ram_with({{self, "4:memory,cpu:/a/b"}, {memory_v1 + "a/b/memory.limit_in_bytes", "8192"},
                        {memory_v1 + "a/memory.limit_in_bytes", "4096"},
                        {memory_v1 + "memory.limit_in_bytes", "9223372036854771712"}}) == 4096,
              "an exact v1 memory controller must count its ancestor limit");
      require(ram_with({{self, "7:memory_other:/a"}, {memory_v1 + "a/memory.limit_in_bytes", "4096"},
                        {memory_v1 + "memory.limit_in_bytes", "-1"}}) == 16384,
              "a similar controller name and the v1 unlimited value must not constrain RAM");
      require(ram_with({{self, "0::/a/b"}, {v2 + "a/b/memory.max", "4096x"},
                        {v2 + "a/memory.max", "8192 1"}, {v2 + "memory.max", "max"},
                        {memory_v1 + "memory.limit_in_bytes", "9223372036854771712"}}, 0) == 0,
              "malformed and unlimited values must leave unknown RAM unknown");
      require(ram_with({{memory_v1 + "memory.limit_in_bytes", "32768"}}) == 16384,
              "a cgroup limit above physical RAM must not increase RAM");
      std::filesystem::remove_all(system_root);
    }
    for (const char* tag : {"bf16", "f16", "f32"}) {
      const auto options = mm::runner_config(qwen_image, qwen_image.precisions.at(tag), "rocm", path).at("models").at(0).at("options");
      require(options.at("offload") == "auto", "Qwen Image on AMD GPUs should stream the transformer when it does not fit");
      require(options.value("bf16_denoise_gemm", false) == (std::string(tag) == "bf16"),
              "Only the BF16 Qwen Image transformer uses BF16 matrix products");
      const auto cuda = mm::runner_config(qwen_image, qwen_image.precisions.at(tag), "cuda", path).at("models").at(0).at("options");
      require(cuda.value("float16_sums", false), "Qwen Image may add up products in F16 on NVIDIA GPUs");
    }
    const auto image_shared = std::filesystem::path("Qwen-Image-2.1-GGUF/shared");
    for (const auto& [tag, precision] : qwen_image.precisions) {
      const auto assets = mm::runner_config(qwen_image, precision, "cpu", path).at("models").at(0).at("assets");
      const auto image_root = path / "Qwen-Image-2.1-GGUF" / tag;
      require(std::filesystem::path(assets.at("root").get<std::string>()) == image_root &&
                  std::filesystem::path(assets.at("shared_root").get<std::string>()) == path / image_shared,
              "Qwen Image should use its precision's transformer and resolve the shared asset directory");
      for (const auto* asset : {"text_encoder.gguf", "vae.gguf", "processor/tokenizer.json", "vae/config.json"}) {
        const auto file = (image_shared / asset).generic_string();
        require(std::find(precision.files.begin(), precision.files.end(), file) != precision.files.end(),
                "Qwen Image precision omitted the shared file " + file);
      }
      require(precision.files.size() == 5, "Qwen Image precision should download one transformer and four shared files");
    }

    const auto& custom = find(catalog, "qwen3-tts-custom");
    const auto& base = find(catalog, "qwen3-tts-base");
    for (const auto backend : {"cpu", "cuda", "rocm", "metal"}) {
      require(mm::default_precision(custom, backend) == "q8_0",
              "Qwen3-TTS CustomVoice should use the Q8_0 default on " + std::string(backend));
      require(mm::default_precision(base, backend) == "q8_0",
              "Qwen3-TTS Base should use the Q8_0 default on " + std::string(backend));
    }
    // Batching has not been built or tested on Windows NVIDIA, so it keeps one request at a time there.
    for (const auto* model : {&base, &custom}) {
      for (const std::string tag : {"f32", "bf16", "q8_0"}) {
        for (const auto& [platform, seats] : {std::pair{std::string("linux-x86_64"), 8}, std::pair{std::string("windows"), 1}}) {
          mm::override_cpu_platform(platform);
          const auto entry = mm::runner_config(*model, model->precisions.at(tag), "cuda", path).at("models").at(0);
          mm::override_cpu_platform("");
          require(entry.at("max_inflight") == seats && entry.at("options").at("max_batch") == seats,
                  "Qwen3-TTS " + tag + " CUDA seats on " + platform);
        }
      }
    }
    // Both named, so the comparison also holds when the test itself runs on Windows.
    const auto q8_0_gb = [&](const char* platform) {
      mm::override_cpu_platform(platform);
      const auto there = mm::Catalog::load(argv[1]);
      mm::override_cpu_platform("");
      return mm::memory_gb(find(there, "qwen3-tts-base").precisions.at("q8_0"), "cuda");
    };
    require(q8_0_gb("windows") < q8_0_gb("linux-x86_64"),
            "Qwen3-TTS on Windows NVIDIA should reserve the memory of one request");
    require(custom.features.value("voice_design", "") == "planned" && !catalog.find("qwen3-tts-design"),
            "Qwen3-TTS VoiceDesign should be a planned feature until its pack exists");
    require(mm::validate_request(custom, {{"voice", "vivian"}, {"seed", 7}},
                                 {{"text", "chapter.txt"}}, "tts").empty(),
            "Qwen3-TTS CustomVoice rejected the documented preset voice and text request");
    require(mm::validate_request(base, {{"ref_text", "This is me talking."}},
                                 {{"text", "Hello there"}, {"ref_audio", "me.wav"}}, "clone").empty(),
            "Qwen3-TTS Base rejected the documented reference transcript request");
    require(mm::validate_request(base, {{"x_vector_only", true}},
                                 {{"text", "Hello there"}, {"ref_audio", "me.wav"}}, "clone").empty(),
            "Qwen3-TTS Base rejected the documented embedding-only clone request");

    const auto& flux = find(catalog, "flux");
    require(mm::default_precision(flux, "cuda") == "q8_0", "FLUX CUDA default should be Q8_0");
    const auto& flux_q8 = flux.precisions.at("q8_0");
    const auto& flux_q4 = flux.precisions.at("q4_k");
    const auto flux_config = mm::runner_config(flux, flux_q8, "cuda", path);
    require(flux_config.at("models").at(0).at("options").at("weight_storage") == "packed",
            "FLUX CUDA default should keep weights packed");
    auto flux_threads = flux_config.at("models").at(0);
    mm::set_threads(flux_threads, 3);
    require(flux_threads.at("options").at("threads") == 3 && flux_threads.at("options").at("text_threads") == 3,
            "--threads should reach the FLUX text encoder");
    const auto q8_memory = mm::memory_gb(flux_q8, "cuda");
    const auto q4_memory = mm::memory_gb(flux_q4, "cuda");
    const auto bf16_memory = mm::memory_gb(flux.precisions.at("bf16"), "cuda");
    require(q4_memory > 0 && q4_memory < q8_memory && q8_memory < 16 && q8_memory < bf16_memory,
            "FLUX CUDA memory should reflect packed Q4_K, packed Q8_0 and the BF16 peak");
    require(flux_q8.memory_by_backend.at("cuda").source == "measured" &&
                flux_q4.memory_by_backend.at("cuda").source == "measured",
            "FLUX packed CUDA peaks should be labeled as measurements");
    require(flux.precisions.at("bf16").memory_by_backend.at("cuda").source == "measured" &&
                mm::format_memory_gb(bf16_memory) == "15 GB",
            "FLUX CUDA BF16 should show its measured peak in decimal GB");
    mm::Precision memory_fallback;
    memory_fallback.memory_gb = 2.5;
    memory_fallback.memory_by_backend.emplace("cuda", mm::MemoryPeak{3.75, "estimate", "device"});
    require(mm::memory_gb(memory_fallback, "cpu") == 2.5, "memory lookup should use the common fallback");
    require(mm::memory_gb(memory_fallback, "cuda") == 3.75, "memory lookup should prefer the backend peak");

    // serve's default budget on an 8 GB computer, a large one, one whose memory is unknown, and one with a larger card.
    constexpr std::uint64_t gib = std::uint64_t{1} << 30;
    constexpr double usual = 24 / mm::gib_in_gb;
    require(mm::default_max_memory_gib(8 * gib, 0) == 8, "the default budget should not exceed main memory");
    require(mm::default_max_memory_gib(128 * gib, 0) == usual && mm::default_max_memory_gib(0, 0) == usual,
            "a large or unknown memory keeps 24 GB");
    require(mm::default_max_memory_gib(16 * gib, 24) == usual, "a card with more memory than the computer counts");
    // Metal's own figures: Apple names 21 GB of 32 and 48 of 64. Logs of an M1 with 16 GB say 11453.25 MB.
    for (const auto& [ram, gpu] : std::map<std::uint64_t, double>{{8, 5.33}, {16, 10.67}, {24, 16}, {32, 21.33}, {64, 48}})
      require(std::abs(static_cast<double>(mm::metal_memory(ram * gib, 0)) / gib - gpu) < 0.01, "the GPU's part of a Mac's memory");
    require(mm::metal_memory(16 * gib, 14336) == 14 * gib && mm::metal_memory(16 * gib, 99999) == 16 * gib,
            "a limit that the user has set counts, up to the whole memory");
    require(mm::default_max_memory_gib(mm::metal_memory(16 * gib, 0), 0) < 10.67 + 0.01, "a Mac's budget is the GPU's part");
    const auto fits_mac = [&](const char* tag, std::uint64_t ram) {
      return mm::minimum_memory_gb(find(catalog, "flux").precisions.at(tag), "metal") <= static_cast<double>(mm::metal_memory(ram * gib, 0)) / gib;
    };
    require(fits_mac("q8_0", 16) && !fits_mac("q8_0", 8) && fits_mac("q4_k", 8), "a 16 GB Mac keeps FLUX.3 in Q8_0, a smaller one takes Q4_K");

    // A Mac's figure is the whole model. Only a model that never holds its weights shows its process footprint.
    require(mm::render_show(find(catalog, "breeze")).find("whole model") != std::string::npos &&
                mm::render_show(find(catalog, "breeze")).find("process footprint") == std::string::npos &&
                mm::render_show(find(catalog, "ltx")).find("process footprint") != std::string::npos,
            "show must say what a Mac's memory figure counts");

    // Kitten TTS runs on CUDA only from the Linux x86-64 CUDA package.
    const auto& kitten = find(catalog, "kitten-tts-2-mini");
    const auto& kitten_cuda = kitten.precisions.at("int8").backends;
    const bool has_cuda = std::find(kitten_cuda.begin(), kitten_cuda.end(), "cuda") != kitten_cuda.end();
#if defined(__linux__) && defined(__x86_64__)
    require(has_cuda, "KittenTTS 2 Mini should list CUDA on Linux x86-64");
#else
    require(!has_cuda && mm::default_precision(kitten, "cuda").empty(),
            "KittenTTS 2 Mini should not offer CUDA outside Linux x86-64");
#endif
    require(mm::render_show(kitten).find("linux-x86_64 only") != std::string::npos,
            "KittenTTS 2 Mini show should name the CUDA platform limit");

    // KittenTTS 2 runs on the kt2n engine on Linux GPUs and Windows NVIDIA, and on the GGUF runner everywhere else.
    const auto& kitten2 = find(catalog, "kitten-tts-2-gguf");
    require(kitten2.precisions.at("ternary").runner == "kitten2" && kitten2.precisions.at("q8_0").runner == "ggml-tts",
            "KittenTTS 2 precisions should name their runners");
    require(mm::default_precision(kitten2, "cpu") == "q8_0", "KittenTTS 2 should default to q8_0 on CPU");
    require(mm::unknown_tags(kitten2, "[Joyful] Well <laugh> [pause:1s] (((so))) x < 5 [3]").empty(),
            "a tag that KittenTTS 2 knows, a mark or plain text was called unknown");
    require(mm::unknown_tags(kitten2, "[happy] Hi [speaking softly] <cry> [happy]").starts_with(
                "KittenTTS 2 GGUF has no tag [happy], [speaking softly], <cry> and may read it aloud. Its tags: [angry] "),
            "an unknown KittenTTS 2 tag got no clear answer");
#if defined(__linux__) && defined(__x86_64__)
    require(mm::default_precision(kitten2, "cuda") == "ternary" && mm::default_precision(kitten2, "rocm") == "ternary",
            "KittenTTS 2 should default to kt2n on Linux GPUs");
#elif defined(_WIN32)
    // The Windows package has kernels for compute capability 8.9: an older card cannot run them, and a newer one is
    // not tested, so only 8.9 takes kt2n by default.
    const auto& ternary = kitten2.precisions.at("ternary");
    require(mm::default_precision(kitten2, "cuda") == "ternary" &&
                ternary.cuda_min_compute_capability == std::pair{8, 9} &&
                ternary.cuda_default_max_compute_capability == std::pair{8, 9},
            "KittenTTS 2 should default to kt2n on Windows only for compute capability 8.9");
    require(mm::default_precision(kitten2, "rocm") == "q8_0", "KittenTTS 2 should default to q8_0 on Windows ROCm");
#else
    require(mm::default_precision(kitten2, "cuda") == "q8_0", "KittenTTS 2 should default to q8_0 elsewhere");
#endif
    require(kitten2.precisions.at("ternary").stream && !kitten2.precisions.at("q8_0").stream,
            "KittenTTS 2 should stream only on kt2n");
    require(mm::render_show(kitten2).find("ggml-tts, kitten2") != std::string::npos,
            "KittenTTS 2 show should list both runners");

    // Diarization takes 8 requests at once on a Mac's processor only where the chip has SME2: without it 4 live streams
    // at once fall behind.
    for (const auto& [platform, sme2, seats] :
         {std::tuple{"darwin-arm64", true, 8}, std::tuple{"darwin-arm64", false, 0}, std::tuple{"ios-arm64", true, 0},
          std::tuple{"linux-x86_64", false, 8}}) {
      mm::override_cpu_platform(platform, sme2);
      const auto& diar = find(catalog, "nemotron-3-diarization");
      for (const auto& [tag, precision] : diar.precisions)
        require(mm::runner_config(diar, precision, "cpu", ".").at("models").at(0).value("cpu_max_inflight", 0) == seats,
                "Wrong diarization CPU seats for " + tag + " on " + platform + (sme2 ? " with SME2" : " without SME2"));
      mm::override_cpu_platform("");
    }

    // Kyutai and Mithi runners ship only in some packages. A package without one refuses the model before any
    // download: the iPhone app has neither.
    const auto cpu_here = [&](const char* platform, const char* id, const char* tag) {
      mm::override_cpu_platform(platform);
      const auto there = mm::Catalog::load(argv[1]);
      mm::override_cpu_platform("");
      const auto& precision = find(there, id).precisions.at(tag);
      const bool cpu = std::find(precision.backends.begin(), precision.backends.end(), "cpu") != precision.backends.end();
      require(cpu != precision.cpu_elsewhere, std::string(id) + " CPU listing and cpu_elsewhere disagree on " + platform);
      return cpu;
    };
    for (const auto* phone : {"android-arm64", "ios-arm64"}) {
      require(cpu_here(phone, "kyutai", "bf16") == (std::string(phone) == "android-arm64"),
              std::string("Of the phones, only Android should run Kyutai: ") + phone);
      require(cpu_here(phone, "mithi", "f32") == (std::string(phone) == "android-arm64"),
              std::string("Of the phones, only Android should run Mithi: ") + phone);
      require(cpu_here(phone, "chatterbox-turbo-clone", "f32") == (std::string(phone) == "android-arm64"),
              std::string("Of the phones, only Android should clone with Turbo on the CPU: ") + phone);
    }
    require(cpu_here("linux-x86_64", "kyutai", "bf16") && cpu_here("windows", "kyutai", "bf16") &&
                cpu_here("linux-arm64", "kyutai", "bf16") && cpu_here("darwin-arm64", "kyutai", "bf16"),
            "Kyutai should run on the CPU on Linux, Windows and the Mac");
    require(cpu_here("linux-x86_64", "mithi", "f32") && cpu_here("linux-arm64", "mithi", "f32") &&
                cpu_here("darwin-arm64", "mithi", "f32") && cpu_here("windows", "mithi", "f32"),
            "Mithi should keep the CPU on the desktop packages that build it");
    require(mm::render_show(find(catalog, "kyutai")).find("linux-x86_64, linux-arm64, windows, android-arm64, darwin-arm64 only") != std::string::npos,
            "Kyutai show should name its CPU platforms");
    // The Android package ships the Cohere runner, so every Cohere pack runs on the phone's CPU. The iPhone app does
    // not carry it.
    for (const auto* id : {"cohere-transcribe-2.0", "cohere-transcribe-2.0-nano"}) {
      for (const auto* tag : {"bf16", "q8_0", "q4_k"}) {
        const auto pack = std::string(id) + ":" + tag;
        require(cpu_here("android-arm64", id, tag), pack + " should run on the Android CPU");
        require(!cpu_here("ios-arm64", id, tag), pack + " should be refused on the iPhone CPU");
      }
    }
    // The clone's f32 and f16 need more than a 4 GB Arm board has, so Arm64 Linux defaults to q8_0. On a 4 GB phone only
    // q4_k ran, so it is the Android default.
    for (const auto& [platform, tag] : {std::pair{"linux-arm64", "q8_0"}, std::pair{"linux-x86_64", "f32"},
                                        std::pair{"android-arm64", "q4_k"}}) {
      mm::override_cpu_platform(platform);
      const auto there = mm::Catalog::load(argv[1]);
      mm::override_cpu_platform("");
      require(mm::default_precision(find(there, "chatterbox-turbo-clone"), "cpu") == tag,
              std::string("Wrong CPU default for Turbo cloning on ") + platform);
      // NVIDIA cloning ships for x86-64, at the same F32 default as its CPU; Arm64 has none.
      require(mm::default_precision(find(there, "chatterbox-turbo-clone"), "cuda") ==
                  (std::string(platform) == "linux-x86_64" ? "f32" : ""),
              std::string("Wrong NVIDIA default for Turbo cloning on ") + platform);
    }
    // Qwen Image makes large pictures only on an NVIDIA GPU under Linux x86-64 (qwen_image_21_limits).
    for (const std::string platform : {"linux-x86_64", "linux-arm64", "windows"}) {
      mm::override_cpu_platform(platform);
      const auto there = mm::Catalog::load(argv[1]);
      mm::override_cpu_platform("");
      for (const auto* id : {"qwen-image-2.1", "qwen-image-2.1-turbo"})
        for (const std::string backend : {"cpu", "cuda", "rocm", "metal"})
          for (const std::string side : {"width", "height", "output_resolution", "size"}) {
            const auto takes = [&](int size) {
              const auto asked = side == "size" ? json(std::to_string(size) + "x512") : json(size);
              return mm::validate_request(find(there, id), {{side, asked}}, nullptr, {}, nullptr, backend).empty();
            };
            require(takes(1024) && takes(2048) == (platform == "linux-x86_64" && backend == "cuda"),
                    std::string("Wrong largest ") + side + " for " + id + " on " + backend + ", " + platform);
          }
    }
    const auto& minimax = find(catalog, "minimax-h3-image");
    for (const auto& [backend, takes] : {std::pair{"cuda", true}, std::pair{"cpu", false}, std::pair{"rocm", false}})
      require(mm::validate_request(minimax, {{"pack_weights", "on"}}, nullptr, {}, nullptr, backend).empty() == takes &&
                  mm::validate_request(minimax, {{"pack_weights", "off"}}, nullptr, {}, nullptr, backend).empty(),
              std::string("pack_weights is for NVIDIA GPUs, not ") + backend);
    // Turbo on an NVIDIA card under Windows: the ggml plugin where Linux has a runner of its own, and the CPU when the
    // card has too little free memory.
    for (const std::string platform : {"linux-x86_64", "windows"}) {
      mm::override_cpu_platform(platform);
      const auto there = mm::Catalog::load(argv[1]);
      for (const std::string id : {"chatterbox-turbo", "chatterbox-turbo-clone"}) {
        const auto& turbo = find(there, id);
        for (const auto& [tag, precision] : turbo.precisions) {
          auto entry = mm::runner_config(turbo, precision, "cuda", ".").at("models").at(0);
          const bool plugin = entry.contains("plugin");
          require(precision.cpu_if_gpu_memory_short == (platform == "windows") &&
                      plugin == (platform == "windows" || id == "chatterbox-turbo-clone") &&
                      (platform != "windows" || precision.memory_by_backend.contains("cuda")),
                  "Wrong NVIDIA settings for " + id + ":" + tag + " on " + platform);
          mm::set_threads(entry, 3);
          const auto& options = entry.at("options");
          require(plugin ? options.at("threads") == 3 : !options.contains("threads"),
                  "Only the ggml Turbo plugin accepts --threads on NVIDIA");
        }
      }
      mm::override_cpu_platform("");
    }
    // The image models' BF16 needs more than a 16 GB Arm board has at 1024x1024, so Arm64 Linux defaults lower.
    for (const auto& [id, arm] : {std::pair{"z-image-turbo", "q4_k"}, std::pair{"flux-2-klein-4b", "q8_0"},
                                  std::pair{"qwen-image-2.1-turbo", "q8_0"}}) {
      for (const auto& [platform, tag] : {std::pair{"linux-arm64", arm}, std::pair{"linux-x86_64", "bf16"}}) {
        mm::override_cpu_platform(platform);
        const auto there = mm::Catalog::load(argv[1]);
        mm::override_cpu_platform("");
        require(mm::default_precision(find(there, id), "cpu") == tag,
                std::string("Wrong CPU default for ") + id + " on " + platform);
      }
    }
    // Sano's CUDA and ROCm runners ship on Linux x86-64; CPU remains available on other platforms.
    for (const std::string platform : {"linux-x86_64", "linux-arm64", "darwin-arm64", "windows", "android-arm64", "ios-arm64"}) {
      mm::override_cpu_platform(platform);
      const auto there = mm::Catalog::load(argv[1]);
      mm::override_cpu_platform("");
      const auto& sano = find(there, "sano");
      const auto& precision = sano.precisions.at("f32");
      const auto expected = platform == "linux-x86_64" ? std::vector<std::string>{"cpu", "cuda", "rocm"}
                                                       : std::vector<std::string>{"cpu"};
      require(precision.backends == expected && precision.default_on == expected,
              "Sano offers the wrong backends on " + platform);
      const auto show = mm::render_show(sano);
      const auto start = show.find("\nPRECISIONS\n");
      const auto end = show.find("\nREQUIREMENTS\n", start);
      require(start != std::string::npos && end != std::string::npos,
              "Sano show omits platform requirements on " + platform);
      const auto listed = show.substr(start, end - start);
      require(platform == "linux-x86_64" ? listed.find("cpu, cuda, rocm") != std::string::npos
                                          : listed.find("cuda") == std::string::npos && listed.find("rocm") == std::string::npos,
              "Sano show reports the wrong backends on " + platform);
    }
    // Z-Image ships for x86-64 and ARM64 Linux and Windows (CPU and CUDA), with q8_0 and q4_k for macOS and q4_k for Android.
    // q8_0 and larger precisions run a 16 GB phone out of memory. Linux ARM64 retains GPU support for source builds.
    for (const std::string platform : {"linux-x86_64", "linux-arm64", "darwin-arm64", "windows", "android-arm64", "ios-arm64"}) {
      mm::override_cpu_platform(platform);
      const auto there = mm::Catalog::load(argv[1]);
      mm::override_cpu_platform("");
      const auto& z_image = find(there, "z-image-turbo");
      for (const std::string tag : {"bf16", "f32", "f16", "q8_0", "q4_k"}) {
        auto expected = std::vector<std::string>{};
        if (platform == "linux-x86_64") expected = {"cpu", "cuda", "rocm"};
        if (platform == "linux-arm64") expected = {"cpu", "cuda", "rocm"};
        if (tag == "f32" && platform == "linux-arm64") expected = {"cpu", "cuda"};
        if (platform == "darwin-arm64" && (tag == "q8_0" || tag == "q4_k")) expected = {"cpu", "metal"};
        // Metal streams their layers; on a 16 GB Mac's CPU bf16 and f16 swap but finish.
        if (platform == "darwin-arm64" && (tag == "bf16" || tag == "f16")) expected = {"cpu", "metal"};
        if (platform == "darwin-arm64" && tag == "f32") expected = {"metal"};
        if (platform == "android-arm64" && tag == "q4_k") expected = {"cpu"};
        if (platform == "windows") {
          expected = {"cpu"};
          if (tag != "f32") expected.push_back("cuda");  // f32 does not load on a 24 GB card
        }
        require(z_image.precisions.at(tag).backends == expected,
                "Z-Image " + tag + " offers the wrong backends on " + platform);
      }
      for (const auto& [tag, linux_peak, generic_peak] :
           {std::tuple{std::string("bf16"), 21.6, 20.0}, std::tuple{std::string("f16"), 21.6, 20.0},
            std::tuple{std::string("f32"), 33.1, 36.0}}) {
        const auto& precision = z_image.precisions.at(tag);
        if (platform == "linux-x86_64") {
          require(mm::memory_gb(precision, "cpu") == linux_peak &&
                      mm::minimum_memory_gb(precision, "cpu") == linux_peak,
                  "Z-Image Linux x86-64 memory peak and minimum for " + tag);
        } else if (platform == "darwin-arm64") {
          require(mm::memory_gb(precision, "metal") == generic_peak &&
                      mm::minimum_memory_gb(precision, "metal") == (tag == "f32" ? 3.9 : 2.2),
                  "Z-Image Mac Metal memory for " + tag + ", whole and with its layers in the file");
          if (tag != "f32")
            require(mm::memory_gb(precision, "cpu") == 18.9, "Z-Image Mac CPU memory peak for " + tag);
        } else if (platform == "linux-arm64" || platform == "windows") {
          require(mm::memory_gb(precision, "cpu") == generic_peak, "Z-Image generic CPU memory figure for " + tag);
        }
      }
      // Each alternate text encoder inherits the platform-selected CPU record and adjusts both peak and minimum.
      if (platform == "linux-x86_64" || platform == "darwin-arm64") {
        const auto& base = z_image.precisions.at("bf16");
        require(mm::with_text_encoder(base, "bf16") == &base, "explicit BF16 text must retain the default");
        for (const auto& [name, delta] : {std::pair{"q8_0", -3.2}, std::pair{"q4_k", -4.9}}) {
          const auto* selected = mm::with_text_encoder(base, name);
          require(selected != nullptr, "alternate text encoder must exist");
          require(std::abs(mm::memory_gb(*selected, "cpu") - (mm::memory_gb(base, "cpu") + delta)) < 1e-9,
                  "alternate text must adjust the selected CPU peak");
          require(std::abs(mm::minimum_memory_gb(*selected, "cpu") -
                           (mm::minimum_memory_gb(base, "cpu") + delta)) < 1e-9,
                  "alternate text must adjust the selected CPU minimum");
          require(selected->memory_by_backend.at("cpu").source == "estimate",
                  "substituted CPU memory must be an estimate");
          require(std::abs(mm::memory_gb(*selected, "metal") - (mm::memory_gb(base, "metal") + delta)) < 1e-9 &&
                      mm::minimum_memory_gb(*selected, "metal") == mm::minimum_memory_gb(base, "metal") &&
                      selected->memory_by_backend.at("metal").source == "estimate",
                  "a Mac's whole model changes with its text encoder, not the least with the encoder in the file");
          const auto& assets = selected->server_config.at("assets");
          require(assets.at("text") == assets.at("tokenizer") &&
                  assets.at("text").get<std::string>().find(std::string("text-encoder-") + name + ".gguf") != std::string::npos,
                  "selected text and tokenizer assets must agree");
        }
      }
      if (platform == "darwin-arm64")
        require(mm::default_precision(z_image, "cpu") == "q8_0",
                "Z-Image should still default to q8_0 on a Mac's CPU");
    }
    // FLUX.3 streams its text encoder, so a smaller one does not move the GPU memory figure.
    {
      const auto& base = find(catalog, "flux").precisions.at("q4_k");
      const auto* small = mm::with_text_encoder(base, "q4_k");
      require(small && std::abs(mm::memory_gb(*small, "cuda") - mm::memory_gb(base, "cuda")) < 1e-9,
              "Wrong memory figure with a 4-bit text encoder for flux");
    }
    // FLUX.2 holds its encoder, so a smaller one lowers the figure.
    for (const auto& [id, delta] : {std::pair{"flux-2-klein-4b", -3.7}}) {
      const auto& base = find(catalog, id).precisions.at("q4_k");
      const auto* small = mm::with_text_encoder(base, "q4_k");
      require(small && std::abs(mm::memory_gb(*small, "cuda") - (mm::memory_gb(base, "cuda") + delta)) < 1e-9,
              std::string("Wrong memory figure with a 4-bit text encoder for ") + id);
    }
    // Simulate iPhone manifest entries without opening a device or reading any weights.
    {
      mm::override_cpu_platform("ios-arm64");
      const auto phone = mm::Catalog::load(argv[1]);
      mm::override_cpu_platform("");
      const auto& model = find(phone, "z-image-turbo");
      const auto& q4 = model.precisions.at("q4_k");
      const auto& q8 = model.precisions.at("q8_0");
      const auto* q4_text = mm::with_text_encoder(q4, "q4_k");
      const auto* q8_transformer = mm::with_text_encoder(q8, "q4_k");
      require(q4_text && q8_transformer, "iPhone cache fixture needs both alternate packs");
      std::set<std::string> cached(q4_text->files.begin(), q4_text->files.end());
      require(mm::phone_precision_cached(q4, cached) && !mm::phone_precision_cached(q8, cached),
              "a complete alternate encoder must mark its own precision cached");
      require(!mm::phone_precision_cached(mm::Precision{}, cached), "an empty precision is not cached");
      require(mm::unshared_phone_files(phone, model, q4, cached) ==
                  std::vector<std::string>(cached.begin(), cached.end()),
              "removing an alternate-only precision must reclaim the whole unshared pack");

      cached.insert(q8_transformer->files.begin(), q8_transformer->files.end());
      std::vector<std::string> unique_q4;
      for (const auto& file : q4_text->files)
        if (std::ranges::find(q8_transformer->files, file) == q8_transformer->files.end()) unique_q4.push_back(file);
      require(unique_q4.size() == 1 && mm::phone_precision_cached(q8, cached) &&
                  mm::unshared_phone_files(phone, model, q4, cached) == unique_q4,
              "a remaining alternate pack keeps its shared encoder and VAE without the default encoder");

      const auto missing = unique_q4.front();
      cached.erase(missing);
      require(!mm::phone_precision_cached(q4, cached) && mm::unshared_phone_files(phone, model, q4, cached).empty(),
              "partial files of an absent tag must not make it cached or remove a complete pack's files");
      cached = std::set<std::string>(q4.files.begin(), q4.files.end());
      cached.insert(q4_text->files.begin(), q4_text->files.end());
      require(mm::unshared_phone_files(phone, model, q4, cached) ==
                  std::vector<std::string>(cached.begin(), cached.end()),
              "one removal plan must include the base and alternate encoder once each");
    }
    // The files that only some settings need go with their precision on a phone, unless another one there lists them.
    {
      const auto root = std::filesystem::temp_directory_path() / "mm_catalog_test_phone_extras";
      std::filesystem::create_directories(root);
      auto manifest = find(catalog, "z-image-turbo").manifest;
      const auto param = manifest.at("params").begin();
      const nlohmann::json when{{param.key(), 1}};
      manifest["extra_files"] = {{"x/all.gguf", when}};
      for (const char* tag : {"q4_k", "q8_0"}) manifest["precisions"][tag]["extra_files"] = {{"x/own.gguf", when}};
      std::ofstream(root / "z-image-turbo.json") << manifest.dump();
      mm::override_cpu_platform("ios-arm64");
      const auto phone = mm::Catalog::load(root);
      mm::override_cpu_platform("");
      std::filesystem::remove_all(root);
      const auto& model = find(phone, "z-image-turbo");
      const auto& q4 = model.precisions.at("q4_k");
      const auto& q8 = model.precisions.at("q8_0");
      std::set<std::string> cached(q4.files.begin(), q4.files.end());
      cached.insert({"x/all.gguf", "x/own.gguf"});
      require(mm::unshared_phone_files(phone, model, q4, cached) == std::vector<std::string>(cached.begin(), cached.end()),
              "removing the only precision on a phone must take its extra files");
      cached.insert(q8.files.begin(), q8.files.end());
      const auto plan = mm::unshared_phone_files(phone, model, q4, cached);
      require(std::ranges::find(plan, "x/all.gguf") == plan.end() && std::ranges::find(plan, "x/own.gguf") == plan.end(),
              "an extra file that another precision on the phone lists must stay");
    }
    {
      const auto root = std::filesystem::temp_directory_path() / "mm_catalog_test_text_encoder_estimate";
      std::filesystem::create_directories(root);
      auto manifest = find(catalog, "z-image-turbo").manifest;
      auto& precision = manifest["precisions"]["q4_k"];
      precision["memory_gb"] = 2.0;
      precision["memory_by_backend"]["cpu"]["memory_gb"] = 5.0;
      precision["memory_by_backend"]["cpu"]["minimum_gb"] = 1.0;
      std::ofstream(root / "z-image-turbo.json") << manifest.dump();
      const auto small = mm::Catalog::load(root);
      std::filesystem::remove_all(root);
      const auto& low = find(small, "z-image-turbo").precisions.at("q4_k");
      const auto* selected = mm::with_text_encoder(low, "q4_k");
      require(selected && selected->memory_gb == 2.0 && mm::memory_gb(*selected, "cpu") == 5.0 &&
                  mm::minimum_memory_gb(*selected, "cpu") == 1.0,
              "Keep the original memory figures when the text encoder delta yields an invalid estimate");
    }
    // On a phone, the image models offer the precisions that ran on a 16 GB one, and default to the largest that ran
    // every time. Qwen Turbo's bf16 and f16 peak at more than a 12 GB phone has, so q8_0 stays its default.
    {
      mm::override_cpu_platform("android-arm64");
      const auto phone = mm::Catalog::load(argv[1]);
      mm::override_cpu_platform("");
      for (const auto& [id, tags, fallback] : std::initializer_list<std::tuple<const char*, std::string, const char*>>{
               {"z-image-turbo", "q4_k", "q4_k"},
               {"flux-2-klein-4b", "f16 q2_k q3_k q4_0 q4_1 q4_k q5_0 q5_1 q5_k q6_k q8_0", "q8_0"},
               {"qwen-image-2.1-turbo", "bf16 f16 f32 q4_k q8_0", "q8_0"}}) {
        std::string offered;
        for (const auto& [tag, precision] : find(phone, id).precisions)
          if (std::find(precision.backends.begin(), precision.backends.end(), "cpu") != precision.backends.end())
            offered += (offered.empty() ? "" : " ") + tag;
        require(offered == tags, std::string(id) + " offers \"" + offered + "\" on a phone");
        require(mm::default_precision(find(phone, id), "cpu") == fallback, std::string(id) + " has the wrong phone default");
      }
    }
    // LTX distilled runs on the CPU of x86-64 and ARM64 Linux and of Windows, with one thread per core on ARM64 Linux.
    for (const std::string platform : {"linux-x86_64", "linux-arm64", "darwin-arm64", "windows", "android-arm64", "ios-arm64"}) {
      mm::override_cpu_platform(platform);
      const auto there = mm::Catalog::load(argv[1]);
      mm::override_cpu_platform("");
      for (const char* tag : {"bf16", "q8_0"}) {
        const auto& backends = find(there, "ltx-2.5-distilled").precisions.at(tag).backends;
        require((std::find(backends.begin(), backends.end(), "cpu") != backends.end()) ==
                    (platform.starts_with("linux-") || platform == "windows"),
                "distilled LTX " + std::string(tag) + " offers the wrong backends on " + platform);
      }
    }
#if defined(__linux__)
    for (const char* tag : {"bf16", "q8_0"}) {
      mm::set_target_platform("linux-arm64", 8);
      const auto entry = mm::runner_config(ltx_fast, ltx_fast.precisions.at(tag), "cpu", path).at("models").at(0);
      mm::set_target_platform("", 0);
      require(entry.at("options").at("threads") == 8,
              "distilled LTX " + std::string(tag) + " should use one thread per core on ARM64 Linux");
    }
#endif
    // The Arm64 backend reads the published VieNeu CPU pack on Android, Arm64 Linux and the Mac; the iPhone does not
    // offer it.
    require(cpu_here("android-arm64", "vieneu-v3-turbo", "int8") && cpu_here("linux-arm64", "vieneu-v3-turbo", "int8") &&
                cpu_here("darwin-arm64", "vieneu-v3-turbo", "int8"),
            "VieNeu should run on the Android, Linux Arm64 and Mac CPUs");
    for (const auto* arm : {"ios-arm64"})
      require(!cpu_here(arm, "vieneu-v3-turbo", "int8"), std::string("VieNeu should be refused on ") + arm);
    require(cpu_here("linux-x86_64", "vieneu-v3-turbo", "int8") && cpu_here("windows", "vieneu-v3-turbo", "int8"),
            "VieNeu should keep the CPU on x86-64 Linux and Windows");
    const auto gpu_here = [&](const char* platform) {
      mm::override_cpu_platform(platform);
      const auto there = mm::Catalog::load(argv[1]);
      mm::override_cpu_platform("");
      return find(there, "vieneu-v3-turbo").precisions.at("bf16").backends;
    };
    require(gpu_here("linux-x86_64") == std::vector<std::string>{"cuda", "rocm", "cpu"} &&
                gpu_here("windows") == std::vector<std::string>{"cuda", "cpu"} &&
                gpu_here("linux-arm64") == std::vector<std::string>{"cpu"} &&
                gpu_here("android-arm64") == std::vector<std::string>{"cpu"},
            "VieNeu BF16 should run on the x86-64 CPU and NVIDIA GPUs of Linux and Windows, on AMD GPUs of Linux and, "
            "on the CPU only, on Linux Arm64 and Android");

    // The Linux package's CUDA libraries start at compute capability 7.5: an older card clones on the CPU.
    for (const auto& [tag, precision] : find(catalog, "chatterbox-turbo-clone").precisions) {
      require(precision.cuda_min_compute_capability == std::pair{7, 5},
              "chatterbox-turbo-clone:" + tag + " lacks its CUDA floor");
    }

    // Every platform-specific CUDA floor must become the effective requirement on that package.
    for (const auto* platform : {"linux-x86_64", "windows"}) {
      mm::override_cpu_platform(platform);
      const auto there = mm::Catalog::load(argv[1]);
      mm::override_cpu_platform("");
      for (const auto* model : there.all()) {
        for (const auto& [tag, precision] : model->precisions) {
          const auto floor = precision.cuda_min_compute_capability_by_platform.find(platform);
          if (floor != precision.cuda_min_compute_capability_by_platform.end()) {
            require(precision.cuda_min_compute_capability == floor->second,
                    model->id + ":" + tag + " selected the wrong CUDA floor on " + platform);
          }
        }
      }
    }

    const auto& kokoro = find(catalog, "kokoro");
    // `run` and `serve` have already compared the files with their last check, so the engines do not check them again.
    for (const auto* model : {&kokoro, &find(catalog, "kitten-tts-2-gguf")})
      for (const auto& [tag, precision] : model->precisions)
        for (const auto& backend : precision.backends)
          if (model == &kokoro || precision.server_config.value("plugin", "") == "kitten2")
            require(!mm::runner_config(*model, precision, backend, path).at("models").at(0)
                         .value("options", json::object()).value("verify_sha256", true),
                    model->id + ":" + tag + " checks its files at every start on " + backend);
    require(mm::validate_request(kokoro, json::object(), {{"text", "Hello."}}, "tts").empty(),
            "Kokoro rejected a text request");
    const auto& kokoro_seed = kokoro.params.at("seed");
    require(kokoro_seed.flag == "--seed" && kokoro_seed.server == "seed" && kokoro_seed.def.is_null() &&
                mm::validate_request(kokoro, {{"seed", 0}}, {{"text", "Hello."}}, "tts").empty() &&
                mm::validate_request(kokoro, {{"seed", 4294967295LL}}, {{"text", "Hello."}}, "tts").empty() &&
                !mm::validate_request(kokoro, {{"seed", 4294967296LL}}, {{"text", "Hello."}}, "tts").empty() &&
                !mm::validate_request(kokoro, {{"seed", -1}}, {{"text", "Hello."}}, "tts").empty(),
            "Kokoro accepts an optional unsigned 32-bit seed");
    require(mm::validate_request(kokoro, {{"voice", "alloy"}}, {{"text", "Hello."}}, "tts").empty() &&
                !mm::validate_request(kokoro, {{"voice", "coral"}}, {{"text", "Hello."}}, "tts").empty() &&
                !mm::validate_request(kokoro, {{"voice", "alloy+af_bella"}}, {{"text", "Hello."}}, "tts").empty(),
            "Kokoro should accept OpenAI voice names on their own only");
    require(catalog.find("tts-1") == &kokoro && catalog.find("whisper-1") == &find(catalog, "whisper-turbo"),
            "OpenAI model names should resolve");
    require(mm::render_list(catalog, {"kokoro"}).find("kokoro") != std::string::npos,
            "pulled Kokoro missing from list");
    const auto only_bf16 = [](const mm::Model&, const mm::Precision& precision) { return precision.tag == "bf16"; };
    require(mm::render_list(catalog, {"kokoro:bf16"}, false, only_bf16).find("cannot run here") == std::string::npos &&
                mm::render_list(catalog, {"kokoro:f32"}, false, only_bf16).find("pulled, cannot run here") !=
                    std::string::npos,
            "a pulled precision without a runner should say that it cannot run");
    const auto list = mm::render_list(catalog, {}, true);
    require(mm::render_show(find(catalog, "kitten-asr-medium-enhanced"))
                    .find("Details  emotion, pauses, emphasis and accent: multimodal run kitten-asr-medium-enhanced ") !=
                std::string::npos &&
                mm::render_show(find(catalog, "kitten-asr-tiny")).find("Details  ") == std::string::npos,
            "show should say how to get the details from an Enhanced model only");
    const auto show = mm::render_show(ltx);
    require(list.find(ltx.id) != std::string::npos, "LTX missing from list --all");
    require(show.find(ltx.id) != std::string::npos && show.find("q8_0") != std::string::npos,
            "LTX show output omitted its ID or a precision");
    auto kokoro_with_integer_default = kokoro;
    kokoro_with_integer_default.params.at("speed").def = 1;
    const auto kokoro_show = mm::render_show(kokoro_with_integer_default);
    require(kokoro_show.find("1.7 GB") != std::string::npos &&
                kokoro_show.find("GiB") == std::string::npos &&
                kokoro_show.find("1.0 ") != std::string::npos,
            "Kokoro should show decimal memory and float defaults");

    for (const auto* model : catalog.all()) {
        const auto voice = model->params.find("voice");
        require(model->kind != "speech" || voice == model->params.end() || !voice->second.values.empty(),
                "a speech model with a voice parameter should list its preset voices");
    }
    // v0.1.1 listed Nano 0.8 int8 as its own model: that name must keep meaning int8, not the model's f32 default.
    require(catalog.find("kitten-tts-nano-0.8-int8") == &find(catalog, "kitten-tts-nano-0.8") &&
                catalog.alias_precision("kitten-tts-nano-0.8-int8") == "int8" &&
                catalog.alias_precision("kitten-tts-nano-0.8").empty() && catalog.alias_precision("kitten-tts").empty(),
            "the old Kitten 0.8 int8 name should select the int8 precision");
    for (const auto* id : {"kitten-tts-nano-0.8", "kitten-tts-micro-0.8", "kitten-tts-mini-0.8"})
      require(find(catalog, id).precisions.contains("int8") && mm::default_precision(find(catalog, id), "cpu") == "f32",
              std::string(id) + " should offer int8 and default to f32");
    // Mithi runs from published files. The folder is written with the host's separator.
    {
      const auto& mithi = find(catalog, "mithi");
      const auto& precision = mithi.precisions.at("f32");
      require(!mm::needs_conversion(mithi, precision) && precision.files.size() == 2, "Mithi should need no conversion");
      for (const std::string backend : {"cpu", "cuda", "rocm"}) {
        const auto entry = mm::runner_config(mithi, precision, backend, "files").at("models").at(0);
        require(entry.at("pack").get<std::string>().ends_with("mithi-v1-flash-f32.gguf") && !entry.at("options").contains("assets") &&
                    entry.at("options").at("text").get<std::string>().ends_with("mithi-v1-flash-text.tar"),
                "Mithi's config on " + backend + " does not name its two files");
      }
    }
    // A Mithi pack converted for one device before the files were published still runs there, without a download.
    {
      const auto home = std::filesystem::temp_directory_path() / "mm_catalog_test_mithi_home";
      std::filesystem::remove_all(home);
      const auto& mithi = find(catalog, "mithi");
      const auto& precision = mithi.precisions.at("f32");
      const auto form = [&](const char* backend) -> const mm::Precision& {
        return mm::installed_form(home, mithi, precision, backend);
      };
      require(&form("cuda") == &precision, "no pack is here yet");
      const auto dir = mm::converted_dir(home, mithi, precision);
      std::filesystem::create_directories(dir / "fe_assets");
      std::ofstream(dir / "mithi.vcmp").put('\n');
      const auto& earlier = form("cuda");
      require(&earlier != &precision && mm::needs_conversion(mithi, earlier) && earlier.files.empty(),
              "the converted CUDA pack should be used");
      const auto entry = mm::runner_config(mithi, earlier, "cuda", dir).at("models").at(0);
      require(std::filesystem::path(entry.at("pack").get<std::string>()).lexically_normal() == dir.lexically_normal() / "" ||
                  std::filesystem::path(entry.at("pack").get<std::string>()).lexically_normal() == dir.lexically_normal(),
              "the converted pack runs from its folder, not " + entry.at("pack").dump());
      require(entry.at("options").contains("assets") && !entry.at("options").contains("text"), "and with its own text data");
      require(&form("cpu") == &precision && &form("rocm") == &precision, "a CUDA pack is for CUDA alone");
      std::filesystem::remove_all(home);
    }
    // A pack from before the native text front end (a Python helper under frontend/) does not count as converted: pull
    // gets the published files.
    {
      const auto root = std::filesystem::temp_directory_path() / "mm_catalog_test_mithi_pack";
      std::filesystem::remove_all(root);
      std::filesystem::create_directories(root / "frontend" / "assets");
      const auto& mithi = *find(catalog, "mithi").precisions.at("f32").earlier;
      require(!mm::converted(mithi, "cpu", root), "an old Mithi pack should not count as converted");
      std::filesystem::create_directories(root / "fe_assets");
      const auto ready = [&](const char* backend) { return mm::converted(mithi, backend, root); };
      require(!mm::converted_any(mithi, root), "Mithi text data alone has no weights");
      std::ofstream(root / "mithi.vcmp").put('\n');
      require(ready("cuda") && !ready("cpu") && !ready("rocm"), "CUDA Mithi weights are for CUDA alone");
      std::ofstream(root / "mithi.json").put('\n');
      require(!ready("rocm"), "ROCm Mithi still needs weights");
      std::ofstream(root / "mithi.safetensors").put('\n');
      require(ready("rocm") && !ready("cpu"), "ROCm Mithi weights cannot run on the CPU");
      for (const auto* name : {"manifest.json", "mithi_decoder_fp32_arch.json", "mithi-v1-flash-cpu.gguf"})
        std::ofstream(root / name).put('\n');
      mm::override_cpu_platform("linux-x86_64");
      require(ready("cpu"), "the published Mithi CPU pack uses GGUF");
      mm::override_cpu_platform("android-arm64");
      require(!ready("cpu"), "Android Mithi cannot read the desktop GGUF");
      std::filesystem::remove(root / "mithi-v1-flash-cpu.gguf");
      std::ofstream(root / "mithi_small.msw").put('\n');
      require(!ready("cpu"), "Mithi still needs its decoder");
      std::ofstream(root / "mithi_decoder_fp32.bin").put('\n');
      require(ready("cpu"), "Android reads locally converted Mithi weights");
      mm::override_cpu_platform("");
      require(ready("cpu") && mm::converted_any(mithi, root), "locally converted Mithi CPU pack missing");
      std::filesystem::remove_all(root);
    }
    // An entry may start a program from "$file:../../.setup/NAME/bin/python" (no shipped one does since Mithi's
    // front end is native). A Windows environment keeps the interpreter at Scripts/python.exe, so the config must point
    // there when bin/python is missing.
    {
      const auto root = std::filesystem::temp_directory_path() / "mm_catalog_test_mithi_python";
      const auto pack = root / "models" / "mithi";
      const auto environment = root / ".setup" / "mithi-cpu-runtime";
      std::filesystem::remove_all(root);
      std::filesystem::create_directories(pack);
      const auto& mithi = find(catalog, "mithi");
      auto with_environment = mithi.precisions.at("f32");
      with_environment.server_config["options"] = {
          {"helper_python", "$file:../../.setup/mithi-cpu-runtime/bin/python"}};
      const auto helper = [&] {
        return std::filesystem::path(mm::runner_config(mithi, with_environment, "cpu", pack)
                                         .at("models").at(0).at("options").at("helper_python").get<std::string>());
      };
      require(helper() == (environment / "bin" / "python").lexically_normal(), "Mithi without an environment");
      std::filesystem::create_directories(environment / "Scripts");
      std::ofstream(environment / "Scripts" / "python.exe").put('\n');
      require(helper() == environment / "Scripts" / "python.exe", "Mithi should use Scripts/python.exe on Windows");
      std::filesystem::create_directories(environment / "bin");
      std::ofstream(environment / "bin" / "python").put('\n');
      require(helper() == environment / "bin" / "python", "Mithi should prefer bin/python when it exists");
      std::filesystem::remove_all(root);
    }
    // cpu_default_platforms: a precision that is the CPU default where the general one does not fit, such as a phone.
    {
      const auto root = std::filesystem::temp_directory_path() / "mm_catalog_test_cpu_default";
      const auto load = [&](const json& manifest, const std::string& platform) {
        std::filesystem::remove_all(root);
        std::filesystem::create_directories(root);
        std::ofstream(root / "whisper-turbo.json") << manifest.dump();
        mm::override_cpu_platform(platform);
        const auto there = mm::Catalog::load(root);
        mm::override_cpu_platform("");
        return mm::default_precision(find(there, "whisper-turbo"), "cpu") + " " +
               mm::default_precision(find(there, "whisper-turbo"), "cuda");
      };
      const auto refused = [&](const json& manifest) {
        try {
          load(manifest, "linux-x86_64");
        } catch (const std::runtime_error&) {
          mm::override_cpu_platform("");
          return true;
        }
        return false;
      };
      auto manifest = find(catalog, "whisper-turbo").manifest;
      manifest["precisions"]["q8_0"]["cpu_default_platforms"] = {"android-arm64"};
      require(load(manifest, "android-arm64") == "q8_0 f16", "the platform should take its own CPU default only");
      require(load(manifest, "linux-x86_64") == "f16 f16", "other platforms should keep the general default");
      auto twice = manifest;
      twice["precisions"]["q4_k"]["cpu_default_platforms"] = {"android-arm64"};
      require(refused(twice), "two CPU defaults on one platform should be refused");
      auto no_cpu = manifest;
      no_cpu["precisions"]["q8_0"]["backends"] = {"cuda"};
      require(refused(no_cpu), "a CPU default without the cpu backend should be refused");
      std::filesystem::remove_all(root);
    }
    // Wan's files: transformer and decoder.
    require(mm::wan_loads_by_phase(9.3, 1.3, 16, 21), "Wan mixed on a 16 GB Radeon should load each part for its phase");
    require(!mm::wan_loads_by_phase(9.3, 1.3, 20, 21) && !mm::wan_loads_by_phase(9.3, 1.3, 24, 21), "Wan mixed fits 20 GB");
    require(!mm::wan_loads_by_phase(9.3, 1.3, 12, 21), "Wan mixed is streamed on a 12 GB Radeon");
    require(!mm::wan_loads_by_phase(5, 1.3, 16, 21), "Wan q8_0 fits 16 GB");
    require(!mm::wan_loads_by_phase(18.6, 2.6, 24, 21), "Wan f32 is streamed on a 24 GB Radeon");
    std::cout << "Loaded " << catalog.all().size() << " models and checked aliases, requests and rendering.\n";
    return 0;
  } catch (const std::exception& error) {
    std::cerr << "error: " << error.what() << '\n';
    return 1;
  }
}
