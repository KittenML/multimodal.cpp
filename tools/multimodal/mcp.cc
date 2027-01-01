// multimodal mcp: the downloaded models as tools for an assistant (Claude, Cursor, VS Code, ...) that speaks the Model
// Context Protocol. The assistant starts this program and exchanges one JSON-RPC message per line with it, so nothing
// listens on the network. Each call is one `multimodal run`: a wrong value gets the error and the hint of the terminal.
// shortcut: a model loads again for each call; keep the last runner if short speech has to start sooner.
#include "cli_options.h"
#include "download.h"
#include "voices.h"

#include <algorithm>
#include <chrono>
#include <condition_variable>
#include <csignal>
#include <ctime>
#include <deque>
#include <fstream>
#include <functional>
#include <iomanip>
#include <iostream>
#include <mutex>
#include <sstream>
#include <thread>

namespace mm {
namespace {

namespace fs = std::filesystem;
using namespace std::chrono_literals;

struct Tool {
  const char *name, *kind, *ending, *description, *needs;
  json fields;
};

json field(const char* type, const char* description) { return {{"type", type}, {"description", description}}; }
json object(const json& from, const char* key) {
  const auto found = from.find(key);
  return found != from.end() && found->is_object() ? *found : json::object();
}
json paths(const char* description) {
  auto list = field("array", description);
  list["items"] = {{"type", "string"}};
  return list;
}

const std::vector<Tool>& tools() {
  static const json prompt = field("string", "What to make, in a sentence or more.");
  static const std::vector<Tool> list{
      {"speak", "speech", ".wav", "Read a text aloud and save it as a sound file.", "text",
       {{"text", field("string", "The words to say. [pause:1.5s] leaves a pause, and [voice:NAME] changes the voice for the words after it.")},
        {"voice", field("string", "A voice of the model. list_models shows them.")}}},
      {"transcribe", "transcription", "", "Write down what is said in a recording. Returns the text.", "audio",
       {{"audio", field("string", "Path of the recording: WAV, MP3, FLAC, M4A, OGG, Opus or AAC.")}}},
      {"make_image", "image", ".png", "Make a picture from a description, or change pictures.", "prompt",
       {{"prompt", prompt}, {"images", paths("Paths of PNG or JPEG pictures to change or combine.")}}},
      {"make_video", "video", ".mp4", "Make a short video from a description. This can take minutes.", "prompt",
       {{"prompt", prompt}, {"images", paths("Path of a PNG or JPEG picture to start from.")}}},
  };
  return list;
}

// make_image starts from a description, so a model that takes none (background removal) is not one of its models.
bool serves(const Tool& tool, const Model& model) {
  return std::string_view(tool.kind) != "image" || model.inputs.contains("prompt");
}

// The downloaded models of one kind, or of all, each with its downloaded precisions.
std::vector<std::pair<const Model*, std::vector<std::string>>> downloaded(const Catalog& catalog, const fs::path& home,
                                                                          const fs::path& files, std::string_view kind) {
  std::vector<std::pair<const Model*, std::vector<std::string>>> found;
  for (const auto* model : catalog.all()) {
    if (!kind.empty() && model->kind != kind) continue;
    std::vector<std::string> tags;
    for (const auto& [tag, precision] : model->precisions)
      if (pulled(home, files, *model, precision)) tags.push_back(tag);
    if (!tags.empty()) found.emplace_back(model, std::move(tags));
  }
  return found;
}

json tool_list(const Catalog& catalog, const fs::path& home, const fs::path& files) {
  json list = json::array({{{"name", "list_models"},
                            {"description", "The models on this computer, with their voices and settings."},
                            {"inputSchema", {{"type", "object"}, {"properties", json::object()}}}}});
  for (const auto& tool : tools()) {
    json fields = tool.fields, names = json::array();
    for (const auto& [model, tags] : downloaded(catalog, home, files, tool.kind))
      if (serves(tool, *model)) names.push_back(model->id);
    fields["model"] = field("string", "The model to use. Leave it out for the first downloaded one that can do this.");
    if (!names.empty()) fields["model"]["enum"] = std::move(names);
    fields["settings"] = field("object", "Settings of the model, such as {\"seed\": 1}. list_models shows their names.");
    fields["save_as"] = field("string", *tool.ending ? "Path of a new file. Leave it out to save in the Downloads folder."
                                                     : "Path of a new .txt, .srt or .vtt file, if the text should be saved.");
    json schema = {{"type", "object"}, {"properties", std::move(fields)}, {"required", json::array({tool.needs})}};
    list.push_back({{"name", tool.name}, {"description", tool.description}, {"inputSchema", std::move(schema)}});
  }
  return list;
}

std::string model_list(const Catalog& catalog, const fs::path& home, const fs::path& files) {
  json list = json::array();
  for (const auto& [model, tags] : downloaded(catalog, home, files, {})) {
    json entry = {{"model", model->id}, {"kind", model->kind}, {"precisions", tags}, {"settings", json::array()}};
    std::vector<std::string> voices;
    for (const auto& [name, param] : model->params) {
      if (name == "voice") voices = param.values;
      else entry["settings"].push_back(name);
    }
    if (!voice_fields(*model).audio.empty())
      for (auto& name : saved_voices()) voices.push_back(std::move(name));
    if (!voices.empty()) entry["voices"] = std::move(voices);
    if (!model->text_tags.empty()) entry["text_tags"] = model->text_tags;
    list.push_back(std::move(entry));
  }
  return list.empty() ? "No model is downloaded. The user can see all models with: multimodal list --all" : list.dump();
}

fs::path new_file(const Tool& tool, const std::string& wanted) {
  if (!wanted.empty()) {
    const auto path = fs::absolute(utf8_path(wanted));
    if (fs::exists(path)) throw CliError(1, wanted + " exists already", "choose another name");
    return path;
  }
#ifdef _WIN32
  const char* home = std::getenv("USERPROFILE");
#else
  const char* home = std::getenv("HOME");
#endif
  auto folder = home && *home ? utf8_path(home) / "Downloads" : fs::path();
  if (std::error_code ignored; !fs::is_directory(folder, ignored)) folder = fs::temp_directory_path();
  const auto now = std::time(nullptr);
  std::ostringstream name;
  name << tool.name << std::put_time(std::localtime(&now), "-%Y-%m-%d-%H%M%S");
  auto path = folder / (name.str() + tool.ending);
  for (int copy = 2; fs::exists(path); ++copy) path = folder / (name.str() + "-" + std::to_string(copy) + tool.ending);
  return path;
}

// Runs one tool. `wanted` is asked again and again meanwhile, and a call that is no longer wanted is stopped.
std::pair<bool, std::string> call_tool(const Catalog& catalog, const fs::path& home, const fs::path& files, const Tool& tool,
                                       const json& input, const std::function<bool()>& wanted) {
  const auto main = input.value(tool.needs, "");
  if (main.empty()) throw CliError(1, std::string(tool.name) + " needs '" + tool.needs + "'", "");
  auto ready = downloaded(catalog, home, files, tool.kind);
  // With no model named, Turbo comes before the other Whisper sizes, which sort ahead of it by name.
  const auto size = std::find_if(ready.begin(), ready.end(), [](const auto& entry) { return entry.first->id.starts_with("whisper-"); });
  const auto turbo = std::find_if(size, ready.end(), [](const auto& entry) { return entry.first->id == "whisper-turbo"; });
  if (turbo != ready.end()) std::rotate(size, turbo, turbo + 1);
  const auto name = input.value("model", "");
  const auto colon = name.find(':');
  const auto* chosen_model = catalog.find(name.substr(0, colon));
  const auto pull = "the user can download it with: multimodal pull " + name;
  const auto found = std::find_if(ready.begin(), ready.end(), [&](const auto& entry) {
    if (!serves(tool, *entry.first)) return false;
    if (!name.empty()) return entry.first == chosen_model;
    // A sound classifier, a speaker embedding, a diarizer and a model that only times a given text write down no words.
    const auto& features = entry.first->features;
    if (features.contains("audio_classification") || features.contains("speaker_embedding")) return false;
    if ((features.contains("alignment") || features.contains("diarization") || features.contains("speaker_diarization")) &&
        !features.contains("transcription"))
      return false;
    // Some speech models only copy a recorded voice, and an assistant that names no model has none to give.
    const auto& tasks = entry.first->tasks;
    return std::string_view(tool.kind) != "speech" || std::find(tasks.begin(), tasks.end(), "tts") != tasks.end();
  });
  if (found == ready.end()) {
    if (chosen_model && chosen_model->kind != tool.kind)
      throw CliError(1, name + " is a model for " + chosen_model->kind, "list_models shows what each model is for");
    if (chosen_model && !serves(tool, *chosen_model))
      throw CliError(1, chosen_model->id + " takes no description, so " + tool.name + " cannot run it",
                     "the user can run it with: multimodal run " + chosen_model->id + " photo.jpg");
    if (chosen_model) throw CliError(1, name + " is not a downloaded model for " + tool.name, pull);
    throw CliError(1, name.empty() ? std::string("no model for ") + tool.name + " is downloaded" : "no model named '" + name + "'",
                   "the user can see all models with: multimodal list --all");
  }
  const auto& [model, tags] = *found;
  auto tag = colon == std::string::npos ? std::string(catalog.alias_precision(name)) : name.substr(colon + 1);
  // A saved voice needs the precision that copies one, where not every precision does.
  const auto voice = input.value("voice", "");
  if (tag.empty() && !voice.empty() && !built_in_voice(*model, voice) && saved_voice(voice)) tag = copying_precision(*model);
  const bool chosen = !tag.empty();
  const auto device = select_device("", model);
  const auto& usual = device.backend;
  if (!chosen) {
    try {
      tag = precision_to_run(*model, "", device).tag;
    } catch (const CliError&) {
      tag = default_precision(*model, usual);  // no precision runs here: the downloaded ones decide
    }
  }
  if (std::find(tags.begin(), tags.end(), tag) == tags.end()) {
    const auto full = model->id + ":" + tag;
    if (chosen) throw CliError(1, full + " is not downloaded", "the user can download it with: multimodal pull " + full);
    // One that runs where the default would, before one that only the CPU can run.
    const auto here = std::find_if(tags.begin(), tags.end(), [&](const auto& one) {
      const auto& backends = model->precisions.at(one).backends;
      return std::find(backends.begin(), backends.end(), usual) != backends.end();
    });
    tag = here == tags.end() ? tags.front() : *here;
  }

  std::vector<std::string> args{utf8(frontend_binary()), "run", model->id + ":" + tag, "--quiet"};
  const auto add = [&](const std::string& flag, const std::string& value) { args.insert(args.end(), {flag, value}); };
  if (!voice.empty()) add("--voice", voice);
  // The call downloads nothing, so a model that was pulled with another text encoder runs with that one.
  if (const auto* here = cached_variant(files, model->precisions.at(tag)); here && !here->text_encoder.empty())
    add("--text-encoder", here->text_encoder);
  for (const auto& path : input.value("images", std::vector<std::string>())) add("--in", "image=" + path);
  const auto settings = input.value("settings", json::object());
  for (const auto& [key, value] : settings.items())
    if (!value.is_null()) add("--set", key + "=" + (value.is_string() ? value.get<std::string>() : value.dump()));
  if (const auto save = input.value("save_as", ""); *tool.ending || !save.empty()) add("--output", utf8(new_file(tool, save)));

  // Words go through a file: they can be longer than a command line may be, and `run` reads a file that they name.
  const auto now = std::chrono::steady_clock::now().time_since_epoch().count();
  const auto text = fs::temp_directory_path() / ("multimodal-mcp-" + std::to_string(now) + ".txt");
  if (std::string_view(tool.needs) == "audio") {
    add("--in", "audio=" + main);
  } else {
    std::ofstream file(text, std::ios::binary);
    fs::permissions(text, fs::perms::owner_read | fs::perms::owner_write);
    file << main;
    if (!file.flush()) throw CliError(1, "cannot write " + utf8(text), "free some space in the temporary folder");
    file.close();
    add("--in", std::string(tool.needs) + "=" + utf8(text));
  }
  // MULTIMODAL_MCP_CALL: do not download, do not replace a file, and stop when the input ends. That is when this
  // program ends, however that happens.
  auto result = run_tool(args, std::chrono::hours(24), {{"MULTIMODAL_MCP_CALL", "1"}}, wanted);
  std::error_code ignored;
  fs::remove(text, ignored);
  while (!result.output.empty() && result.output.back() == '\n') result.output.pop_back();
  return {result.code == 0, std::move(result.output)};
}

}  // namespace

int mcp_main(const Catalog& catalog, const fs::path& home, const fs::path& files) {
  std::mutex mutex;  // guards everything below, and the output
  std::condition_variable changed;
  std::deque<json> calls;
  json running;  // the ID of the call that a model works on
  bool stop = false, ended = false;
#ifndef _WIN32
  // Without SA_RESTART a signal ends the wait for the next line, and then the model and its files go too.
  struct sigaction finish {};
  finish.sa_handler = [](int) {};
  sigaction(SIGTERM, &finish, nullptr);
  sigaction(SIGINT, &finish, nullptr);
#endif

  const auto send = [](json message) {
    message["jsonrpc"] = "2.0";
    std::cout << message.dump(-1, ' ', false, json::error_handler_t::replace) << std::endl;
  };
  const auto refuse = [&](const json& id, int code, const std::string& text) {
    send({{"id", id}, {"error", {{"code", code}, {"message", text}}}});
  };

  // Models run one at a time, while the loop below goes on reading.
  std::thread worker([&] {
    std::unique_lock lock(mutex);
    for (;;) {
      changed.wait(lock, [&] { return ended || !calls.empty(); });
      if (ended) return;
      const json call = std::move(calls.front());
      calls.pop_front();
      running = call["id"];
      stop = false;
      lock.unlock();

      std::pair<bool, std::string> result;
      const auto began = std::chrono::steady_clock::now();
      auto told = began;
      try {
        const auto& params = call["params"];
        const auto name = params.at("name").get<std::string>();
        auto input = object(params, "arguments");
        for (auto it = input.begin(); it != input.end();) it = it->is_null() ? input.erase(it) : std::next(it);  // null: not given
        const auto token = object(params, "_meta").value("progressToken", json());
        if (name == "list_models") {
          result = {true, model_list(catalog, home, files)};
        } else {
          const auto tool = std::find_if(tools().begin(), tools().end(), [&](const auto& entry) { return name == entry.name; });
          result = call_tool(catalog, home, files, *tool, input, [&] {
            const auto now = std::chrono::steady_clock::now();
            const std::lock_guard guard(mutex);
            if (!token.is_null() && now - told > 5s) {  // some assistants give up on a call that shows no sign of life
              told = now;
              const auto seconds = std::chrono::duration_cast<std::chrono::seconds>(now - began).count();
              send({{"method", "notifications/progress"}, {"params", {{"progressToken", token}, {"progress", seconds}}}});
            }
            return !stop;
          });
        }
      } catch (const CliError& error) {
        result = {false, std::string("error: ") + error.what() + (error.hint.empty() ? "" : "\nhint: " + error.hint)};
      } catch (const std::exception& error) {
        result = {false, std::string("error: ") + error.what()};
      }

      lock.lock();
      const auto content = json::array({{{"type", "text"}, {"text", result.second}}});
      if (!stop) send({{"id", running}, {"result", {{"content", content}, {"isError", !result.first}}}});
      running = nullptr;
    }
  });

  for (std::string line; std::getline(std::cin, line);) {
    if (line.find_first_not_of(" \t\r") == std::string::npos) continue;
    const auto message = json::parse(line, nullptr, false);
    const std::lock_guard lock(mutex);
    if (!message.is_object() || !message.contains("method") || !message["method"].is_string()) {
      // An answer to a request is not for us: this program sends none.
      if (!message.is_object() || !message.contains("result"))
        refuse(nullptr, message.is_discarded() ? -32700 : -32600, "expected one JSON-RPC request per line");
      continue;
    }
    const auto method = message["method"].get<std::string>();
    const auto params = object(message, "params");
    const auto id = message.value("id", json());
    if (method == "notifications/cancelled") {
      const auto which = params.value("requestId", json());
      if (!which.is_null() && which == running) stop = true;
      else std::erase_if(calls, [&](const auto& call) { return call["id"] == which; });
    } else if (id.is_null()) {
      continue;
    } else if (method == "initialize") {
      const auto wanted = params.value("protocolVersion", json());
      const bool known = wanted == "2024-11-05" || wanted == "2025-06-18";
      // Clients of 2025-03-26 may put several requests into one line, which only that version has.
      const json version = known ? wanted : wanted == "2025-03-26" ? "2024-11-05" : "2025-11-25";
      send({{"id", id}, {"result", {{"protocolVersion", version},
                                    {"capabilities", {{"tools", json::object()}}},
                                    {"serverInfo", {{"name", "multimodal"}, {"title", "Multimodal.cpp"}, {"version", MM_VERSION}}},
                                    {"instructions", "Speech, transcripts, pictures and videos with models on this computer."}}}});
    } else if (method == "ping") {
      send({{"id", id}, {"result", json::object()}});
    } else if (method == "tools/list") {
      send({{"id", id}, {"result", {{"tools", tool_list(catalog, home, files)}}}});
    } else if (method == "tools/call") {
      const auto name = params.value("name", json());
      if (name != "list_models" &&
          std::none_of(tools().begin(), tools().end(), [&](const auto& tool) { return name == tool.name; })) {
        refuse(id, -32602, "unknown tool");
        continue;
      }
      calls.push_back({{"id", id}, {"params", params}});
      changed.notify_all();
    } else {
      refuse(id, -32601, "unknown method " + method);
    }
  }
  {
    const std::lock_guard lock(mutex);
    ended = stop = true;
  }
  changed.notify_all();
  worker.join();
  return 0;
}

}  // namespace mm
